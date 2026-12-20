"""Proposed paired diagnostic sampling, independent of the actual commitment picks.

Call select() on Run.prepare's entries before either arm gathers any rows.
An entry is (request_index, start_token, live_token_count, first_child_serial).
The standalone dry run checks scheduling arithmetic only.
"""

import json
from collections import Counter
from pathlib import Path
from random import Random

LENGTH, BATCH, SPACING = 8192, 24, 1100
NK = {"qkv_proj": (6144, 4096), "o_proj": (4096, 4096), "gate_up_proj": (28672, 4096), "down_proj": (4096, 14336)}


def select(entries, step, seed):
    """One live position per nonempty role, layer and projection, paired across arms."""
    pools = {"prefill": [], "decode": []}
    stock = blocks = decode = 0
    for request, position, count, serial in entries:
        prompt = position < LENGTH
        if not (
            0 <= request < BATCH
            and 0 <= position
            and 0 < count
            and 0 <= serial
            and serial + (count + 127) // 128 <= SPACING
        ):
            raise ValueError("unexpected request block")
        if (prompt and position + count > LENGTH) or (not prompt and count != 1):
            raise ValueError("unexpected phase boundary or speculation")
        if prompt:
            for j in range(count):
                pools["prefill"].append(
                    (request, position + j, stock + j, blocks + j // 128, j % 128, serial + j // 128)
                )
            blocks += (count + 127) // 128
        else:
            pools["decode"].append((request, position, stock, decode, 0, serial))
            decode += 1
        stock += count
    if stock < 1024:
        return
    if stock != LENGTH:
        raise ValueError("covered schedule changed")
    for phase, pool in pools.items():
        if not pool:
            continue
        for layer in range(32):
            for op, (n, k) in NK.items():
                rng = Random(f"paired-audit-v1/{seed}/{step}/{phase}/{layer}/{op}")
                req, pos, global_row, block, local_row, serial = rng.choice(pool)
                col = rng.randrange(n)
                packed = (col * pow(97, -1, n)) % n if op == "qkv_proj" else col
                yield {
                    "step": step,
                    "phase": phase,
                    "layer": layer,
                    "op": op,
                    "request": req,
                    "token": pos,
                    "logical_channel": col,
                    "mac_weight": len(pool) * n * k,
                    "pearl_corner": (global_row // 4 * 4, col // 64 * 64),
                    "rotated_corner": (local_row // 4 * 4, packed // 64 * 64),
                    "rotated_block": block,
                    "child_slot": req * SPACING + serial,
                }


def illustrative_schedule():
    """One synthetic row order compatible with the prefix totals, never recovery of actual rows."""
    pos, serial = Counter(), Counter()
    for _ in range(BATCH + 1):
        left, entries = LENGTH, []
        for req in range(BATCH):
            n = min(left, LENGTH - pos[req] if pos[req] < LENGTH else 1)
            entries.append((req, pos[req], n, serial[req]))
            pos[req] += n
            serial[req] += (n + 127) // 128
            left -= n
            if not left:
                break
        yield entries


def dry_run():
    root = Path(__file__).resolve().parents[1] / "pouw-side-handoff-20261219"
    records = json.loads((root / "results/profile-h100-measurements.json").read_text())["events"]
    counts, weights, rows = Counter(), Counter(), Counter()
    for step, entries in enumerate(illustrative_schedule()):
        live = sum(e[2] for e in entries)
        for _, pos, n, _ in entries:
            rows[live >= 1024, "prefill" if pos < LENGTH else "decode"] += n
        for draw in select(entries, step, "dry-run-0"):
            phase, op = draw["phase"], draw["op"]
            counts[phase] += 1
            weights[phase, op] += draw["mac_weight"]
            x = draw["logical_channel"]
            physical = (x * pow(97, -1, 6144)) % 6144 if op == "qkv_proj" else x
            if op == "qkv_proj":
                assert physical * 97 % 6144 == x
            assert draw["rotated_corner"][1] <= physical < draw["rotated_corner"][1] + 64
            assert draw["pearl_corner"][1] <= x < draw["pearl_corner"][1] + 64
            assert phase != "decode" or draw["rotated_corner"][0] == 0
    assert counts == {"prefill": 3072, "decode": 2944}
    assert rows == {(True, "prefill"): 196354, (True, "decode"): 254, (False, "prefill"): 254, (False, "decode"): 23}
    checked = Counter()
    for event in records:
        if (
            event.get("mode") not in ("pearl", "rotate")
            or event.get("outputs") not in (28, 1024)
            or "coverage" not in event
        ):
            continue
        assert event["projection_calls"] == 3072 and not event["declined"]
        for (phase, op), macs in weights.items():
            assert event["coverage"][phase]["by_projection"][op] == macs
        checked[event["mode"], event["outputs"]] += 1
    assert len(checked) == 4
    print("Synthetic map only. Draws per arm:", dict(counts))
    print("Matching saved per-phase and per-projection totals:", dict(checked))
    print("Scheduled MACs represented by selection weights:", sum(weights.values()))
    print("Long eligibility and remote credit: unmeasured")


if __name__ == "__main__":
    dry_run()
