"""CPU scheduling, equivalence gates and replay-index validation."""

import copy
import unittest
from dataclasses import asdict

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

    def test_analyzer(self):
        from .analyze_prep_sweep import CHECKS, REVISION, load_index, report
        from .noise_regression import A_HEADER, B_HEADER

        prompts, index = load_index()
        records = [
            {"suite": "prep-sweep", "layers": list(range(32)), "event": "start"},
            {
                "event": "sweep_design",
                "cases": {p: list(bs) for p, bs in CASES.items()},
                "checkpoint": {"download_commit": REVISION},
                "a_header": A_HEADER,
                "b_header": B_HEADER,
            },
        ]
        for phase, batches in CASES.items():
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
                    emit(event="checked", layer=i, arms=names[2:], **ev)
                emit(
                    event="accuracy",
                    clean={"agreement_top1": 1},
                    proof={"predictions": batch * 128, "agreement_top1": 1},
                    checked=names[2:],
                )
                n = len(names) * (5 if phase == "streams" else 3)
                sample = {
                    "wall_us": [10.0] * n,
                    "gpu_us": [9.0] * n,
                    "wall_us_median": 10.0,
                    "gpu_us_median": 9.0,
                }
                emit(event="timings", arms=names, rounds=n, times=dict.fromkeys(names, sample))
        records.append({"event": "complete", "cases": 8})
        self.assertEqual(len(report(records)), 51)
        with self.assertRaises(ValueError):
            report(records[:-1])
        item = next(r for r in records if r["event"] == "checked")
        item["opening_sha256"][0] = "00" * 32
        with self.assertRaisesRegex(ValueError, "requires fresh replay"):
            report(records)
