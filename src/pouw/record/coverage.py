"""Coverage: how much of a run's multiply-adds ran the noisy multiplication, and how much accepted proofs credit.

A run directory from scripts/run_e2e.sh with STEPS=1 and SHAPES=1 holds
steps.jsonl (patches/0004, one line per forward pass), gemm_shapes.jsonl
(patches/0003, one line per int7 GEMM that ran outside a CUDA graph),
verifier.jsonl, serving_since, and the model's config.json. Work before
serving_since is vLLM's warm-up and is left out.

Every multiply-add is counted from the forward passes and the model's shape.
Work that wasn't noisy gets the first reason that applies, in this order:

| Reason | Work |
|---|---|
| format | Linear layers not stored as 7-bit integers, and the bf16 lm_head |
| attention | Products of activations with activations: query-key scores and the value sum |
| cuda_graph | 7-bit layers in a forward pass replayed from a CUDA graph |
| small_batch | 7-bit layers in an eager forward pass under the plugin's 1,024-token minimum |
| other | 7-bit layers in an eager forward pass of 1,024 tokens or more that still ran plain |
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

MIN_M = 1024
LINEAR = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
OPS = (*LINEAR, "lm_head", "attention")
REASONS = ("format", "attention", "cuda_graph", "small_batch", "other")
# The checkpoint's module names for the first matrix of each fused vLLM layer.
FIRST_MODULE = {
    "qkv_proj": "self_attn.q_proj",
    "o_proj": "self_attn.o_proj",
    "gate_up_proj": "mlp.gate_proj",
    "down_proj": "mlp.down_proj",
}


@dataclass(frozen=True)
class Model:
    """A dense decoder's shape, and which of its linear layers are stored as 7-bit integers."""

    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    int7: dict[str, frozenset[int]]

    @classmethod
    def from_config(cls, path: Path) -> Model:
        c = json.loads(path.read_text())
        heads = c["num_attention_heads"]
        layers = c["num_hidden_layers"]
        targets = [
            t[3:]
            for group in c.get("quantization_config", {}).get("config_groups", {}).values()
            if group["weights"]["num_bits"] == 7 and group["weights"]["type"] == "int"
            for t in group["targets"]
            if t.startswith("re:")
        ]
        int7 = {
            op: frozenset(
                i for i in range(layers) if any(re.fullmatch(t, f"model.layers.{i}.{module}") for t in targets)
            )
            for op, module in FIRST_MODULE.items()
        }
        return cls(
            layers=layers,
            hidden=c["hidden_size"],
            intermediate=c["intermediate_size"],
            heads=heads,
            kv_heads=c.get("num_key_value_heads", heads),
            head_dim=c.get("head_dim", c["hidden_size"] // heads),
            vocab=c["vocab_size"],
            int7=int7,
        )

    def nk(self, op: str) -> tuple[int, int]:
        """A linear layer's output and input widths, as vLLM fuses it."""
        q = self.heads * self.head_dim
        return {
            "qkv_proj": (q + 2 * self.kv_heads * self.head_dim, self.hidden),
            "o_proj": (self.hidden, q),
            "gate_up_proj": (2 * self.intermediate, self.hidden),
            "down_proj": (self.hidden, self.intermediate),
            "lm_head": (self.vocab, self.hidden),
        }[op]

    def per_token(self, op: str) -> tuple[int, int]:
        """Multiply-adds per token in one op across all layers: (7-bit, other formats)."""
        n, k = self.nk(op)
        int7 = len(self.int7[op])
        return n * k * int7, n * k * (self.layers - int7)

    def attention_per_pair(self) -> int:
        """Multiply-adds per query-key pair across all layers: the score and the value sum."""
        return 2 * self.heads * self.head_dim * self.layers

    def op_of_shape(self, n: int, k: int) -> str | None:
        return next((op for op in LINEAR if self.nk(op) == (n, k)), None)


@dataclass
class Tally:
    total: float = 0.0
    noisy: float = 0.0
    proven: float = 0.0
    proofs: int = 0

    def __post_init__(self):
        self.reasons: dict[str, float] = defaultdict(float)

    def shares(self, total: float) -> dict:
        """This operation's numbers as shares of the run's total multiply-adds."""
        return {
            "macs": self.total,
            "share": self.total / total if total else 0.0,
            "noisy_share": self.noisy / total if total else 0.0,
            "proven_share": self.proven / total if total else 0.0,
            "proofs": self.proofs,
            "proven_spread": 1 / math.sqrt(self.proofs) if self.proofs else None,
            "uncovered_share": {r: self.reasons[r] / total for r in REASONS if self.reasons[r]} if total else {},
        }


class RunCoverage:
    """One run's multiply-adds by operation: how many ran noisy, how many proofs credit, and why the rest didn't."""

    def __init__(self, run: Path, config: Path | None = None):
        self.run = run
        self.model = Model.from_config(config or run / "config.json")
        since = float((run / "serving_since").read_text())
        self.steps = self._read(run / "steps.jsonl", since)
        self.gemms = self._read(run / "gemm_shapes.jsonl", since)
        self.verdicts = self._read(run / "verifier.jsonl", since)
        self.tallies = {op: Tally() for op in OPS}
        self._count_steps()
        self._count_noisy()
        self._count_proven()

    @staticmethod
    def _read(path: Path, since: float) -> list[dict]:
        if not path.exists():
            return []
        rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
        return [r for r in rows if r["time"] >= since]

    def _count_steps(self) -> None:
        """Every multiply-add in each forward pass, and the reason the 7-bit work in plain passes earned no proofs."""
        self.expected_noisy: dict[str, float] = defaultdict(float)
        for s in self.steps:
            for op in (*LINEAR, "lm_head"):
                rows = s["reqs"] if op == "lm_head" else s["tokens"]
                int7, other = self.model.per_token(op) if op != "lm_head" else (0, math.prod(self.model.nk("lm_head")))
                t = self.tallies[op]
                t.total += rows * (int7 + other)
                t.reasons["format"] += rows * other
                if not int7:
                    continue
                if s["graph"] != "NONE":
                    t.reasons["cuda_graph"] += rows * int7
                elif s["padded"] < MIN_M:
                    t.reasons["small_batch"] += rows * int7
                else:
                    self.expected_noisy[op] += rows * int7
            attention = s["pairs"] * self.model.attention_per_pair()
            self.tallies["attention"].total += attention
            self.tallies["attention"].reasons["attention"] += attention

    def _count_noisy(self) -> None:
        for g in self.gemms:
            op = self.model.op_of_shape(g["n"], g["k"])
            if g["noisy"] and op:
                self.tallies[op].noisy += g["m"] * g["n"] * g["k"]
        for op in LINEAR:
            self.tallies[op].reasons["other"] += max(0.0, self.expected_noisy[op] - self.tallies[op].noisy)

    def _count_proven(self) -> None:
        for v in self.verdicts:
            if v["accepted"]:
                t = self.tallies[v["weight"].split(".")[-2]]
                t.proven += v["work"]
                t.proofs += 1

    def report(self) -> dict:
        total = sum(t.total for t in self.tallies.values())
        proofs = sum(t.proofs for t in self.tallies.values())
        return {
            "run": self.run.name,
            "macs": total,
            "steps": len(self.steps),
            "steps_by_graph_mode": dict(Counter(s["graph"] for s in self.steps)),
            "tokens": sum(s["tokens"] for s in self.steps),
            "padded_tokens": sum(s["padded"] for s in self.steps),
            "int7_gemms_logged": len(self.gemms),
            "submissions": len(self.verdicts),
            "rejected": sum(not v["accepted"] for v in self.verdicts),
            "rejected_by_check": dict(Counter(v["check"] for v in self.verdicts if not v["accepted"])),
            "share": 1.0,
            "noisy_share": sum(t.noisy for t in self.tallies.values()) / total if total else 0.0,
            "proven_share": sum(t.proven for t in self.tallies.values()) / total if total else 0.0,
            "proofs": proofs,
            "proven_spread": 1 / math.sqrt(proofs) if proofs else None,
            "uncovered_share": {r: sum(t.reasons[r] for t in self.tallies.values()) / total for r in REASONS}
            if total
            else {},
            "ops": {op: t.shares(total) for op, t in self.tallies.items()},
        }

    @staticmethod
    def table(report: dict) -> str:
        """A report as a Markdown table: shares of all multiply-adds, in percent."""
        head = "| Operation | Share | Noisy | Proven (spread) | " + " | ".join(REASONS) + " |"
        lines = [f"{report['run']}: {report['macs']:.3g} multiply-adds in {report['steps']} forward passes", "", head]
        lines.append("|" + "---|" * (4 + len(REASONS)))
        for op, r in [*report["ops"].items(), ("all", report)]:
            spread = f" (±{r['proven_spread'] * 100:.0f}%, {r['proofs']})" if r["proven_spread"] else ""
            cells = [f"{r['uncovered_share'].get(reason, 0) * 100:.1f}" for reason in REASONS]
            lines.append(
                f"| {op} | {r['share'] * 100:.1f} | {r['noisy_share'] * 100:.1f} | "
                f"{r['proven_share'] * 100:.1f}{spread} | " + " | ".join(cells) + " |"
            )
        return "\n".join(lines)
