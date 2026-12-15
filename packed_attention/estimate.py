"""Recompute the shape comparison from the workspace root with python3 -m packed_attention.estimate."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .estimate_full_coverage import HEADS, KV_HEADS, LAYERS, D, shape, up

R = 32
HERE = Path(__file__).resolve().parent / "runs"
assert (HEADS, KV_HEADS, D) == (32, 8, 128)


def product(m, n, k, segments, count):
    """Logical MACs in direct rank-32 prep and correction, without hardware alignment."""
    return Counter(
        {
            "main": count * m * n * k,
            "correction": count * m * n * 2 * R * segments,
            "a_noise_and_projection": count * 2 * m * k * R,
            "b_noise_and_projection": count * 2 * n * k * R,
            "b_gram_and_transform": count * R**2 * (k + n * segments),
        }
    )


def att(q, length, alignment, packed):
    m = up(q * (HEADS // KV_HEADS), alignment)
    qk = product(m, up(length, 64), 1024, 8 if packed else 1, LAYERS * (1 if packed else 8))
    pv = product(m, 128, max(1024, up(length, 512)), 1, LAYERS * KV_HEADS)
    return qk + pv


def scenario(prompt, outputs, batch, alignment, packed):
    old = shape(prompt, outputs, batch)
    costs = att(prompt, prompt, alignment, packed)
    for step in range(1, outputs):
        costs.update(att(1, prompt + step, alignment, packed))
    dense = old["planned_macs"]["dense"] + old["planned_macs"]["head"]
    useful = old["useful_macs"]["total"]
    if not packed:
        assert old["planned_macs"]["total"] == dense + costs["main"]
    return dict(
        prompt=prompt,
        outputs=outputs,
        decode_batch=batch,
        prefill_batch=old["prefill_batch"],
        packed=packed,
        attention_m_alignment=alignment,
        useful_model_macs=useful,
        scheduled_dense_and_head=dense,
        attention_macs=costs,
        main_over_useful=(dense + costs["main"]) / useful,
        with_attention_prep_and_correction=(dense + sum(costs.values())) / useful,
    )


def check_trials():
    trials = json.loads((HERE / "results.json").read_text())
    assert len(trials) == 72
    report = {}
    for device in ("H100", "B200"):
        matches = [t for t in trials if t["profile"] == device]
        assert len(matches) == 36
        stats = {
            k: sum(t[k] for t in matches)
            for k in ("admitted_matching_hashes", "policy_rejections", "missing_window_mismatches")
        }
        assert stats["admitted_matching_hashes"] + stats["policy_rejections"] == 1017
        assert stats["missing_window_mismatches"] == stats["admitted_matching_hashes"] * (8 if device == "H100" else 1)
        for label, spread, balance in (("normal", 1, False), ("uneven", 4, False), ("balanced", 4, True)):
            group = [t for t in matches if t["spread"] == spread and t["balance"] == balance]
            assert len(group) == 12
            stats[label] = {
                k: mean(t[k] for t in group)
                for k in (
                    "score_relative_l2",
                    "output_relative_l2",
                    "plain_fp8_output_relative_l2",
                    "mean_softmax_total_variation",
                )
            }
        report[device] = stats
    return report


def check_paired():
    trials = json.loads((HERE / "paired_results.json").read_text())
    assert len(trials) == 36
    report = []
    for device in ("H100", "B200"):
        for passes in range(3):
            group = [t for t in trials if t["profile"] == device and t["pv_signed_hadamard_passes"] == passes]
            assert len(group) == 6
            stats = {
                k: sum(t[k] for t in group)
                for k in ("qk_matching", "pv_matching", "qk_rejections", "pv_rejections", "missing_window_mismatches")
            }
            assert stats["qk_matching"] + stats["qk_rejections"] == 774
            assert stats["pv_matching"] + stats["pv_rejections"] == 774
            assert stats["missing_window_mismatches"] == (stats["qk_matching"] + stats["pv_matching"]) * (
                8 if device == "H100" else 1
            )
            diagnostics = [entry for t in group for entry in t["pv_rejection_details"]]
            assert len(diagnostics) == stats["pv_rejections"] and all(d["failures"] for d in diagnostics)
            report.append(
                dict(
                    profile=device,
                    passes=passes,
                    **stats,
                    failures=Counter(f.split(":")[0] for entry in diagnostics for f in entry["failures"]),
                    output_relative_l2=mean(t["output_relative_l2"] for t in group),
                    plain_fp8_output_relative_l2=mean(t["plain_fp8_output_relative_l2"] for t in group),
                )
            )
    return report


if __name__ == "__main__":
    report = {
        "scope": "Logical MACs only, relative to useful causal model MACs. No timing prediction.",
        "assumptions": [
            "Same proposed dense/head schedule as estimate_full_coverage.py. Full rectangles for attention.",
            "Second ratio adds direct noise, projections, Gram factors and output correction ONLY to attention.",
            "Fresh B every attention invocation. No KV reuse across steps. Rank 32 with no physical padding of rank.",
            "Excludes dense/head proof overhead, nonlinear ops, memory, hashing, launches, verification and idle time.",
            "Only row alignment 64 is in the existing prototype. Smaller alignments are counterfactuals.",
        ],
        "cpu_replay": check_trials(),
        "paired_cpu_replay": check_paired(),
        "scenarios": [
            scenario(2048, out, b, rows, packed)
            for out in (1, 64, 1024)
            for b in (1, 8, 32, 64)
            for rows, packed in [(64, False), (64, True), (16, True), (4, True)]
        ],
    }
    print(json.dumps(report, indent=2))
