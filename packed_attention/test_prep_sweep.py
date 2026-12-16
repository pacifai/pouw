"""CPU scheduling, equivalence gates and replay-index validation."""

import copy
import unittest
from collections import Counter
from dataclasses import asdict
from itertools import pairwise, permutations

import torch

from .device_prep import stream_count
from .optimized import Variant
from .prep_sweep import CASES, CONTROLS, equivalent, selection
from .test_hopper import simulate


class Validation(unittest.TestCase):
    def test_sweep(self):
        self.assertEqual([stream_count(32, x) for x in (8, 16, 32)], [8, 16, 32])
        self.assertEqual([stream_count(16, x) for x in (8, 16, 32)], [8, 16, 16])
        for b, k in ((1, 0), (2, 2), (4, 4), (8, 8)):
            self.assertEqual(stream_count(b, 8), k)
        for batch, cap in ((0, 8), (65, 16), (4, 64), (True, 8), (8, 8.0)):
            with self.assertRaises(ValueError):
                stream_count(batch, cap)
        self.assertEqual([x.name for x in selection("streams", 32)], ["streams8", "streams16", "streams32"])
        self.assertEqual([x.name for x in selection("streams", 16)], ["streams8", "streams16"])
        for b in CASES["kernels"]:
            self.assertEqual(
                [x.name for x in selection("kernels", b)], ["streams8", "pack", "commit", "noise", "combined"]
            )
        with self.assertRaises(ValueError):
            selection("streams", 8)
        with self.assertRaises(ValueError):
            Variant("incomplete", batch_noise=True)

    def test_check_all_bytes(self):
        q = torch.ones(1, 1, 32, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 128, 8, 128, dtype=torch.bfloat16)
        _, p, _, totals, hashes = simulate(q, k, True)
        ref = (((p, None, totals, hashes),), q)
        equivalent(ref, copy.deepcopy(ref))
        targets = (
            lambda x: x[0][0][0].ready.keys,
            lambda x: x[0][0][0].proofs[0][0],
            lambda x: x[0][0][2],
            lambda x: x[0][0][3],
            lambda x: x[1],
        )
        for target in targets:
            trial = copy.deepcopy(ref)
            target(trial).view(torch.uint8).view(-1)[0] ^= 1
            with self.assertRaises(RuntimeError):
                equivalent(ref, trial)

    @staticmethod
    def records(suite, cases):
        from .analyze_prep_sweep import CHECKS, REVISION, load_index
        from .noise_regression import A_HEADER, B_HEADER

        prompts, index = load_index()
        records = [
            {"suite": suite, "layers": list(range(32)), "event": "start"},
            {
                "event": "sweep_design",
                "cases": {p: list(bs) for p, bs in cases.items()},
                "checkpoint": {"download_commit": REVISION},
                "a_header": A_HEADER,
                "b_header": B_HEADER,
            },
        ]
        if suite in ("graph-ab", "factorial"):
            records.extend({"event": "preflight", "name": n} for n in CHECKS["streams"] | CHECKS["kernels"])
        for phase, batches in cases.items():
            records.extend({"event": "preflight", "name": n} for n in CHECKS[phase])
            for batch in batches:

                def emit(batch=batch, phase=phase, **data):
                    records.append({"batch": batch, "phase": phase, **data})

                configs = selection(phase, batch)
                names = [*CONTROLS, *(v.name for v in configs)]
                emit(event="case", arms=names, prompts=prompts[:batch])
                for v in configs:
                    emit(
                        event="captured",
                        arm=v.name,
                        config=asdict(v),
                        streams=0 if v.batch_noise else stream_count(batch, v.stream_limit),
                    )
                    if phase == "factorial":
                        records[-1]["correction_streams"] = int(v.overlap)
                for i in range(32):
                    if batch <= 2:
                        audit = {
                            "tiles_checked": batch * 256,
                            "matched_admissible": batch * 256,
                            "rejected": 0,
                            "mismatched_tiles": 0,
                            "matched_causal_qk_macs": batch * 4096 * 8256,
                            "useful_causal_qk_macs": batch * 4096 * 8256,
                        }
                        ev = {"audit": audit}
                    else:
                        ev = {"opening_sha256": [index[i, j]["sha256"] for j in range(batch)]}
                    if phase == "factorial":
                        ev["retained_tiles"] = {v.name: batch * (192 if v.causal else 256) for v in configs}
                    emit(event="checked", layer=i, arms=names[2:], **ev)
                emit(
                    event="accuracy",
                    clean={"agreement_top1": 1},
                    proof={"predictions": batch * 128, "agreement_top1": 1},
                    checked=names[2:],
                )
                if phase in ("graph", "factorial"):
                    records[-1]["direct_verified"] = sorted(v.name for v in configs if v.direct_inputs)
                n = len(names) * (5 if phase in ("streams", "graph") else 3)
                sample = {
                    "wall_us": [10.0] * n,
                    "gpu_us": [9.0] * n,
                    "wall_us_median": 10.0,
                    "gpu_us_median": 9.0,
                }
                times = dict.fromkeys(names, sample)
                if phase == "graph":
                    times["both"] = {**sample, "wall_us": [8.0] * n, "wall_us_median": 8.0}
                emit(event="timings", arms=names, rounds=n, times=times)
                if phase == "factorial":
                    from .factorial import balanced_orders

                    records[-1]["orders"] = balanced_orders(names)
        records.append({"event": "complete", "cases": sum(map(len, cases.values()))})
        return records

    def test_analyzer(self):
        from .analyze_prep_sweep import report

        records = self.records("prep-sweep", CASES)
        self.assertEqual(len(report(records)), 51)
        with self.assertRaises(ValueError):
            report(records[:-1])
        item = next(r for r in records if r["event"] == "checked")
        item["opening_sha256"][0] = "00" * 32
        with self.assertRaisesRegex(ValueError, "requires fresh replay"):
            report(records)

    def test_graph_analyzer(self):
        from .analyze_prep_sweep import report
        from .prep_sweep import GRAPH_CASES

        records = self.records("graph-ab", GRAPH_CASES)
        summary = report(records)
        self.assertEqual(len(summary), 48)
        fast = next(x for x in summary if x["arm"] == "both")
        self.assertEqual(fast["paired_control"], "combined")
        self.assertEqual(fast["speedup_vs_combined"], 1.25)
        self.assertEqual(fast["wins_vs_combined"], 40)
        self.assertEqual(fast["paired_saved_median_ms"], 0.002)
        self.assertEqual(fast["matched_pct"], 100)
        for gate in ("GpuProjections", "CudaReadout", "GpuNoise"):
            with self.assertRaisesRegex(ValueError, "preflight"):
                report([r for r in records if r.get("name") != gate])
        for key in ("rejected", "mismatched_tiles", "matched_causal_qk_macs"):
            bad = copy.deepcopy(records)
            audit = next(x["audit"] for x in bad if "audit" in x)
            audit[key] += 1
            with self.assertRaisesRegex(ValueError, "incomplete QK coverage"):
                report(bad)
        bad = copy.deepcopy(records)
        next(x for x in bad if x.get("arm") == "both")["config"]["fuse_projections"] = False
        with self.assertRaisesRegex(ValueError, "wrong graph configuration"):
            report(bad)
        next(x for x in records if x["event"] == "accuracy")["direct_verified"].pop()
        with self.assertRaisesRegex(ValueError, "direct inputs unverified"):
            report(records)

    def test_factorial_analyzer(self):
        from .analyze_prep_sweep import report, trial_orders
        from .prep_sweep import FACTORIAL_CASES

        records = self.records("factorial", FACTORIAL_CASES)
        summary = report(records)
        self.assertEqual(len(summary), 18)
        previous, causal = summary[2], summary[-1]
        self.assertEqual(previous["arm"], "previous")
        self.assertEqual(previous["tiles"], 131072)
        self.assertEqual(previous["rectangular_pct"], 100)
        self.assertEqual(causal["arm"], "overlap_center_lean_causal")
        self.assertEqual(causal["rounds"], 54)
        self.assertEqual(causal["paired_control"], "previous")
        self.assertEqual(causal["matched_pct"], 100)
        self.assertEqual(causal["matched_qk_macs"], previous["matched_qk_macs"])
        self.assertEqual(causal["physical_qk_macs"], 25769803776)
        self.assertEqual(causal["tiles"], 98304)
        self.assertEqual(causal["matched_tiles"], 98304)
        self.assertEqual(causal["rectangular_pct"], 75)
        self.assertEqual(causal["omitted_tiles"], 32768)
        trials = records[-2]
        orders = trial_orders(trials)
        self.assertEqual(orders, trials["orders"])
        adjacent = Counter(pair for order in orders for pair in pairwise(order))
        self.assertEqual(adjacent, {pair: 3 for pair in permutations(trials["arms"], 2)})
        for gate in ("GpuMasked", "GpuProjections", "CudaReadout", "GpuNoise"):
            with self.assertRaisesRegex(ValueError, "preflight"):
                report([r for r in records if r.get("name") != gate])
        for flag in ("center", "lean", "causal", "fuse_projections"):
            bad = copy.deepcopy(records)
            next(x for x in bad if x.get("arm") == causal["arm"])["config"][flag] = False
            with self.assertRaisesRegex(ValueError, "wrong graph configuration"):
                report(bad)
        wrong_count = copy.deepcopy(records)
        next(x for x in wrong_count if "retained_tiles" in x)["retained_tiles"]["causal"] += 1
        with self.assertRaisesRegex(ValueError, "retained tile"):
            report(wrong_count)
        for field, value, error in (
            ("retained_tiles", {"causal": 16 * 256}, "retained tile"),
            ("correction_streams", 1, "correction stream"),
            ("direct_verified", [], "direct inputs"),
            ("opening_sha256", ["00" * 32] * 16, "fresh replay"),
            ("orders", [], "invalid timing order"),
            ("orders", [records[-2]["arms"]] * 54, "unbalanced timing order"),
        ):
            bad = copy.deepcopy(records)
            next(x for x in bad if field in x)[field] = value
            with self.assertRaisesRegex(ValueError, error):
                report(bad)
