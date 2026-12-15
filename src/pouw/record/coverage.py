"""Coverage: how much of a run's multiply-adds ran the noisy multiplication, and how much accepted proofs credit.

A run directory from scripts/run_e2e.sh with STEPS=1 and SHAPES=1 holds
steps.jsonl (patches/0004, one line per forward pass), gemm_shapes.jsonl
(patches/0003, one line per linear call that ran outside a CUDA graph, with
the plugin's reason when it ran plain), verifier.jsonl, vllm.log,
serving_since, and the model's config.json. Work before serving_since is
vLLM's warm-up and is left out.

Every multiply-add is counted from the forward passes and the model's shape.
Work that wasn't noisy gets one reason:

| Reason | Work |
|---|---|
| format | The lm_head, which the plugin doesn't prove |
| attention | Products of activations with activations: query-key scores and the value sum |
| cuda_graph | Linear layers in a forward pass replayed from a CUDA graph |
| a plugin reason | Linear calls the plugin logged as plain, such as small_batch or admission_closed |
| unlogged | Linear work in eager forward passes that the plugin's log doesn't account for |

The plugin pads a noisy batch up to a fixed number of rows. The padding is
proven work that no token asked for, so it is reported beside the noisy work
and outside the run's total.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

LINEAR = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
OPS = (*LINEAR, "lm_head", "attention")
NOISY = "noisy"
# What upstream's plugin logs for each winning tile, in vllm.log.
WINNER_LINES = {
    "sent": "handed to the gateway",
    "dropped_by_acceptance_rule": "not jackpot-admissible",
    "stale": "became stale",
}


@dataclass(frozen=True)
class Model:
    """A dense decoder's shape."""

    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int

    @classmethod
    def from_config(cls, path: Path) -> Model:
        c = json.loads(path.read_text())
        heads = c["num_attention_heads"]
        layers = c["num_hidden_layers"]
        return cls(
            layers=layers,
            hidden=c["hidden_size"],
            intermediate=c["intermediate_size"],
            heads=heads,
            kv_heads=c.get("num_key_value_heads", heads),
            head_dim=c.get("head_dim", c["hidden_size"] // heads),
            vocab=c["vocab_size"],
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

    def per_token(self, op: str) -> int:
        """Multiply-adds per token in one linear op across all layers."""
        n, k = self.nk(op)
        return n * k * self.layers

    def attention_per_pair(self) -> int:
        """Multiply-adds per query-key pair across all layers: the score and the value sum."""
        return 2 * self.heads * self.head_dim * self.layers

    def op_of_shape(self, n: int, k: int) -> str | None:
        matches = [op for op in (*LINEAR, "lm_head") if self.nk(op) == (n, k)]
        return matches[0] if len(matches) == 1 else None


@dataclass
class Tally:
    total: float = 0.0
    noisy: float = 0.0
    # Rows the plugin added to fill a noisy batch, in multiply-adds.
    padding: float = 0.0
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
            "padding_share": self.padding / total if total else 0.0,
            "proven_share": self.proven / total if total else 0.0,
            "proofs": self.proofs,
            "proven_spread": 1 / math.sqrt(self.proofs) if self.proofs else None,
            "uncovered_share": {r: macs / total for r, macs in self.reasons.items() if macs} if total else {},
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
        self._count_linear_calls()
        self._count_proven()

    @staticmethod
    def _read(path: Path, since: float) -> list[dict]:
        if not path.exists():
            return []
        rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
        return [r for r in rows if r["time"] >= since]

    def _count_steps(self) -> None:
        """Every multiply-add in each forward pass, with the reasons a forward pass alone decides."""
        for s in self.steps:
            for op in LINEAR:
                macs = s["tokens"] * self.model.per_token(op)
                self.tallies[op].total += macs
                if s["graph"] != "NONE":
                    self.tallies[op].reasons["cuda_graph"] += macs
            lm_head = s["reqs"] * math.prod(self.model.nk("lm_head"))
            self.tallies["lm_head"].total += lm_head
            attention = s["pairs"] * self.model.attention_per_pair()
            self.tallies["attention"].total += attention
            self.tallies["attention"].reasons["attention"] += attention

    def _count_linear_calls(self) -> None:
        """The plugin's own account of each linear call, and what is left over."""
        self._unknown_gemms = 0
        for g in self.gemms:
            layer = g.get("layer")
            op = layer.rsplit(".", 1)[-1] if isinstance(layer, str) else g.get("operation")
            if op is None:
                op = self.model.op_of_shape(g["n"], g["k"])
            if op not in (*LINEAR, "lm_head") or self.model.nk(op) != (g["n"], g["k"]):
                self._unknown_gemms += 1
                continue
            t, per_row = self.tallies[op], g["n"] * g["k"]
            if g["outcome"] == NOISY:
                t.noisy += g["m"] * per_row
                t.padding += (g["rows"] - g["m"]) * per_row
            else:
                t.reasons[g["outcome"]] += g["m"] * per_row
        for op in (*LINEAR, "lm_head"):
            t = self.tallies[op]
            reason = "format" if op == "lm_head" else "unlogged"
            t.reasons[reason] += max(0.0, t.total - t.noisy - sum(t.reasons.values()))

    def full_coverage_audit(self) -> dict:
        """Require every modeled multiplication to be noisy; this audits logs, not cryptographic work credit."""
        errors = []
        if not self.steps or not self.gemms:
            errors.append("missing measured forward or multiplication records")
        if self._unknown_gemms:
            errors.append(f"{self._unknown_gemms} multiplication records have unknown or mismatched operations")
        tokens = sum(step["tokens"] for step in self.steps)
        expected_rows = {"lm_head": sum(step["reqs"] for step in self.steps)}
        for layer in range(self.model.layers):
            for op in LINEAR:
                group = "self_attn" if op in ("qkv_proj", "o_proj") else "mlp"
                expected_rows[f"model.layers.{layer}.{group}.{op}"] = tokens
        actual_rows = Counter()
        for gemm in self.gemms:
            layer = gemm.get("layer")
            if layer not in expected_rows:
                errors.append("multiplication record lacks a recognized model-layer identity")
                continue
            actual_rows[layer] += gemm["m"]
        for layer, expected in expected_rows.items():
            if actual_rows[layer] != expected:
                errors.append(f"{layer}: {actual_rows[layer]} logged rows versus {expected} required")
        for op, tally in self.tallies.items():
            values = (tally.total, tally.noisy, tally.padding, *tally.reasons.values())
            if any(not math.isfinite(value) or value < 0 for value in values):
                errors.append(f"{op}: invalid work count")
                continue
            if tally.noisy != tally.total:
                errors.append(f"{op}: {tally.noisy:g} noisy MACs versus {tally.total:g} required")
            for reason, count in tally.reasons.items():
                if count:
                    errors.append(f"{op}: {count:g} MACs bypassed the noisy path ({reason})")
        if not sum(t.total for t in self.tallies.values()):
            errors.append("empty modeled workload")
        return {
            "passed": not errors,
            "errors": list(dict.fromkeys(errors)),
            "scope": "All modeled decoder matrix multiplications; padding is separate. Log audit only.",
        }

    def _count_winners(self) -> dict[str, int]:
        """Winning tiles by what the plugin did with them, over the whole run, warm-up included."""
        log = self.run / "vllm.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        return {outcome: text.count(line) for outcome, line in WINNER_LINES.items()}

    def _count_proven(self) -> None:
        for v in self.verdicts:
            if v["accepted"]:
                t = self.tallies[v["weight"].split(",", 1)[0].split(".")[-2]]
                t.proven += v["work"]
                t.proofs += 1

    def report(self) -> dict:
        total = sum(t.total for t in self.tallies.values())
        proofs = sum(t.proofs for t in self.tallies.values())
        noisy = sum(t.noisy for t in self.tallies.values())
        proven = sum(t.proven for t in self.tallies.values())
        seconds = max((s["time"] for s in self.steps), default=0) - min((s["time"] for s in self.steps), default=0)
        reasons = sorted({r for t in self.tallies.values() for r, macs in t.reasons.items() if macs})
        return {
            "run": self.run.name,
            "macs": total,
            "steps": len(self.steps),
            "steps_by_graph_mode": dict(Counter(s["graph"] for s in self.steps)),
            "tokens": sum(s["tokens"] for s in self.steps),
            "padded_tokens": sum(s["padded"] for s in self.steps),
            "linear_calls_logged": len(self.gemms),
            "seconds": seconds,
            "noisy_per_s": noisy / seconds if seconds else None,
            "proven_per_s": proven / seconds if seconds else None,
            "winners": self._count_winners(),
            "submissions": len(self.verdicts),
            "rejected": sum(not v["accepted"] for v in self.verdicts),
            "rejected_by_check": dict(Counter(v["check"] for v in self.verdicts if not v["accepted"])),
            "share": 1.0,
            "noisy_share": noisy / total if total else 0.0,
            "padding_share": sum(t.padding for t in self.tallies.values()) / total if total else 0.0,
            "proven_share": proven / total if total else 0.0,
            "proofs": proofs,
            "proven_spread": 1 / math.sqrt(proofs) if proofs else None,
            "uncovered_share": {r: sum(t.reasons[r] for t in self.tallies.values()) / total for r in reasons}
            if total
            else {},
            "ops": {op: t.shares(total) for op, t in self.tallies.items()},
            "full_coverage_audit": self.full_coverage_audit(),
        }

    @staticmethod
    def table(report: dict) -> str:
        """A report as a Markdown table: shares of all multiply-adds, in percent."""
        reasons = list(report["uncovered_share"])
        head = "| Operation | Share | Noisy | Padding | Proven (spread) | " + " | ".join(reasons) + " |"
        lines = [f"{report['run']}: {report['macs']:.3g} multiply-adds in {report['steps']} forward passes", "", head]
        lines.append("|" + "---|" * (5 + len(reasons)))
        for op, r in [*report["ops"].items(), ("all", report)]:
            spread = f" (±{r['proven_spread'] * 100:.0f}%, {r['proofs']})" if r["proven_spread"] else ""
            cells = [f"{r['uncovered_share'].get(reason, 0) * 100:.1f}" for reason in reasons]
            lines.append(
                f"| {op} | {r['share'] * 100:.1f} | {r['noisy_share'] * 100:.1f} | {r['padding_share'] * 100:.1f} | "
                f"{r['proven_share'] * 100:.1f}{spread} | " + " | ".join(cells) + " |"
            )
        winners = ", ".join(f"{n} {outcome.replace('_', ' ')}" for outcome, n in report["winners"].items())
        lines += ["", f"winning tiles: {winners}"]
        if report["seconds"]:
            lines.append(
                f"over {report['seconds']:.0f} s: {report['noisy_per_s']:.3g} noisy and "
                f"{report['proven_per_s']:.3g} proven multiply-adds per second"
            )
        return "\n".join(lines)
