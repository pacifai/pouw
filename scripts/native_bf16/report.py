"""Check the complete BF16 sweep and report bit differences and paired costs."""

import argparse
import json
import math
import statistics
from pathlib import Path


def report(records):
    if not records or records[-1].get("event") != "complete":
        raise ValueError("incomplete benchmark")

    def select(event, **attrs):
        rows = [r for r in records if r["event"] == event and all(r[k] == v for k, v in attrs.items())]
        if len(rows) != 1:
            raise ValueError(f"missing or duplicate {event} {attrs}")
        return rows[0]

    settings = select("serving_start")
    select("serving_complete")
    select("isolated_complete")
    if select("checked")["tiles"] != 384:
        raise ValueError("incomplete integer fixture")
    batches = [1, 2, 4, 8, 16]
    periods = [None, 0, 16, 32, 64, 128, 256, 512]
    if (
        settings["batches"] != batches
        or settings["intervals"] != periods
        or settings["checkpoint_scope"] != "dense+head"
    ):
        raise ValueError("wrong sweep")
    steps = settings["decode_steps"] + 1
    repeats = settings["repeats"]
    if steps != 9 or repeats < 3 or settings["projections_per_step"] != 129:
        raise ValueError("wrong workload")
    for op in ("qkv", "o", "gate_up", "down", "head", "isolated_qk", "isolated_pv"):
        for m in [1, 128] if op.startswith("isolated") else [*batches, 128]:
            for period in periods:
                row = select("isolated", operation=op, rows=m, interval=period)
                if row["checkpoints"] != (math.ceil(row["k"] / period) if period else 0):
                    raise ValueError("checkpoint count mismatch")

    results = []
    for batch in batches:
        trials = {
            p: [select("serving_trial", batch=batch, interval=p, repeat=i) for i in range(repeats)] for p in periods
        }
        for p in periods:
            audit = select("serving_audit", batch=batch, interval=p)
            if audit["digests"] != (129 * steps if p else 0):
                raise ValueError("missing digests")
            for key in ["A", "B"] if p else ["A"] if p == 0 else []:
                check = audit["against"][key]
                if len(check["layers"]) != steps or len(check["logits"]["mismatches"]) != steps:
                    raise ValueError("missing bit checks")
            timing = {}
            for metric in ("prefill_ms", "decode_ms", "generate_ms"):
                values = [t[metric] for t in trials[p]]
                if not all(math.isfinite(x) and x > 0 for x in values):
                    raise ValueError("invalid time")
                timing[metric] = {"median": statistics.median(values)}
                for arm, ref in (("A", None), ("B", 0)):
                    ratios = [x / trial[metric] for x, trial in zip(values, trials[ref], strict=True)]
                    timing[metric][arm] = (statistics.median(ratios) - 1) * 100
            deltas = {}
            for key in ("against_a", "against_b", "against_warmup"):
                counts = [trial[key]["mismatches"] for trial in trials[p]]
                if any(len(c) != steps for c in counts):
                    raise ValueError("incomplete timed logit checks")
                deltas[key] = (sum(c[0] for c in counts), sum(sum(c[1:]) for c in counts))
            results.append((batch, p, timing, deltas, audit["against"]))
    return results


def render(rows):
    yield "Time in ms. Parentheses give paired median overhead vs A and vs B."
    yield "Bit differences count unequal values. Logits show prefill/decode over all timed trials."
    yield "A = vLLM, B = plain Hopper, C = checkpoint interval. Dense and head only."
    yield "batch arm | prefill | decode/step | generation | logits vs A, B, same-arm warmup | audit values vs A, B"
    for batch, p, timing, deltas, audit in rows:
        arm = "A" if p is None else "B" if p == 0 else f"C{p}"
        times = " | ".join(f"{t['median']:.2f} ({t['A']:+.1f}%, {t['B']:+.1f}%)" for t in timing.values())
        bits = ", ".join(f"{a}/{b}" for a, b in deltas.values())
        layers = ", ".join(
            str(sum(t["mismatches"] for t in audit[arm]["layers"])) if arm in audit else "–" for arm in ("A", "B")
        )
        yield f"{batch} {arm} | {times} | {bits} | {layers}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print("\n".join(render(report([json.loads(line) for line in args.log.read_text().splitlines()]))))
