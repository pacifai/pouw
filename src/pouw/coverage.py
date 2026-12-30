"""Coverage: how much of a run's multiply-adds ran the noisy multiplication.

A run directory holds steps.jsonl (patches/0004, one line per forward pass,
with the noisy multiplications in it), serving_since, and the model's
config.json. Work before serving_since is vLLM's warm-up and is left out.

Every multiply-add is counted from the forward passes and the model's shape.
Work that wasn't noisy gets one reason:

| Reason | Work |
|---|---|
| skipped_layer | The output layer, lm_head, when it ran without noise, as it does unless patches/0011 is turned on |
| attention | Products of activations with activations: query-key scores and the value sum |
| no_graph | Linear layers in a forward pass that ran outside vLLM's CUDA graphs, where the plugin adds no noise |
| plain_in_graph | Linear layers that a graph runs plain, such as those of a batch under the plugin's minimum |

The plugin pads a noisy batch up to a fixed number of rows. No token asked
for the padding, so it is reported beside the noisy work
and outside the run's total.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

LINEAR = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
OPS = (*LINEAR, "lm_head", "attention")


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


@dataclass
class Tally:
    total: float = 0.0
    noisy: float = 0.0
    # Rows the plugin added to fill a noisy batch, in multiply-adds.
    padding: float = 0.0

    def __post_init__(self):
        self.reasons: dict[str, float] = defaultdict(float)

    def shares(self, total: float) -> dict:
        """This operation's numbers as shares of the run's total multiply-adds."""
        return {
            "macs": self.total,
            "share": self.total / total if total else 0.0,
            "noisy_share": self.noisy / total if total else 0.0,
            "padding_share": self.padding / total if total else 0.0,
            "uncovered_share": {r: macs / total for r, macs in self.reasons.items() if macs} if total else {},
        }


class RunCoverage:
    """One run's multiply-adds by operation: how many ran noisy, and why the rest didn't."""

    def __init__(self, run: Path, config: Path | None = None):
        self.run = run
        self.model = Model.from_config(config or run / "config.json")
        since = float((run / "serving_since").read_text())
        self.steps = self._read(run / "steps.jsonl", since)
        self.tallies = {op: Tally() for op in OPS}
        for step in self.steps:
            self._count_linear(step)
            self._count_output_layer(step)
            self._count_attention(step)

    @staticmethod
    def _read(path: Path, since: float) -> list[dict]:
        if not path.exists():
            return []
        rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
        return [r for r in rows if r["time"] >= since]

    def _count_linear(self, step: dict) -> None:
        """A forward pass's linear layers: those that ran noisy, and why the rest didn't."""
        noisy = {(launch["n"], launch["k"], launch["rows"]): launch["launches"] for launch in step["noisy"]}
        for op in LINEAR:
            t, (n, k) = self.tallies[op], self.model.nk(op)
            total = step["tokens"] * self.model.per_token(op)
            covered = 0
            for (launch_n, launch_k, rows), launches in noisy.items():
                if (launch_n, launch_k) == (n, k):
                    covered += step["tokens"] * n * k * launches
                    t.padding += (rows - step["tokens"]) * n * k * launches
            t.total += total
            t.noisy += covered
            t.reasons["no_graph" if step["graph"] == "NONE" else "plain_in_graph"] += total - covered

    def _count_output_layer(self, step: dict) -> None:
        """The output layer multiplies one row for each request in the pass, and needs no graph of vLLM's."""
        t, (n, k) = self.tallies["lm_head"], self.model.nk("lm_head")
        rows = sum(
            launch["rows"] * launch["launches"] for launch in step["noisy"] if (launch["n"], launch["k"]) == (n, k)
        )
        covered = min(rows, step["reqs"])
        t.total += step["reqs"] * n * k
        t.noisy += covered * n * k
        t.padding += (rows - covered) * n * k
        t.reasons["skipped_layer"] += (step["reqs"] - covered) * n * k

    def _count_attention(self, step: dict) -> None:
        """Never noisy: it multiplies activations by each other."""
        attention = step["pairs"] * self.model.attention_per_pair()
        self.tallies["attention"].total += attention
        self.tallies["attention"].reasons["attention"] += attention

    def report(self) -> dict:
        total = sum(t.total for t in self.tallies.values())
        noisy = sum(t.noisy for t in self.tallies.values())
        seconds = max((s["time"] for s in self.steps), default=0) - min((s["time"] for s in self.steps), default=0)
        reasons = sorted({r for t in self.tallies.values() for r, macs in t.reasons.items() if macs})
        return {
            "run": self.run.name,
            "macs": total,
            "steps": len(self.steps),
            "steps_by_graph_mode": dict(Counter(s["graph"] for s in self.steps)),
            "tokens": sum(s["tokens"] for s in self.steps),
            "padded_tokens": sum(s["padded"] for s in self.steps),
            "noisy_launches": sum(launch["launches"] for s in self.steps for launch in s["noisy"]),
            "seconds": seconds,
            "noisy_per_s": noisy / seconds if seconds else None,
            "share": 1.0,
            "noisy_share": noisy / total if total else 0.0,
            "padding_share": sum(t.padding for t in self.tallies.values()) / total if total else 0.0,
            "uncovered_share": {r: sum(t.reasons[r] for t in self.tallies.values()) / total for r in reasons}
            if total
            else {},
            "ops": {op: t.shares(total) for op, t in self.tallies.items()},
        }

    @staticmethod
    def table(report: dict) -> str:
        """A report as a Markdown table: shares of all multiply-adds, in percent."""
        reasons = list(report["uncovered_share"])
        head = "| Operation | Share | Noisy | Padding | " + " | ".join(reasons) + " |"
        lines = [f"{report['run']}: {report['macs']:.3g} multiply-adds in {report['steps']} forward passes", "", head]
        lines.append("|" + "---|" * (4 + len(reasons)))
        for op, r in [*report["ops"].items(), ("all", report)]:
            cells = [f"{r['uncovered_share'].get(reason, 0) * 100:.1f}" for reason in reasons]
            lines.append(
                f"| {op} | {r['share'] * 100:.1f} | {r['noisy_share'] * 100:.1f} | {r['padding_share'] * 100:.1f} | "
                + " | ".join(cells)
                + " |"
            )
        if report["seconds"]:
            lines += ["", f"over {report['seconds']:.0f} s: {report['noisy_per_s']:.3g} noisy multiply-adds per second"]
        return "\n".join(lines)
