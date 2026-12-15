"""CPU-only replay tests with real proof openings and deterministic worker ordering."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

from . import parallel_audit as replay
from .packed_qk import ticket
from .rotation import rank_one
from .test_hopper import simulate


class SequenceReuse(unittest.TestCase):
    def setUp(self):
        # Use the CPU verifier directly without starting twelve Python processes.
        executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.enterContext(patch.object(replay, "_pool", return_value=(executor, 12)))
        self.enterContext(patch("pouw.upstream.job_header.os.urandom", np.random.default_rng(4107).bytes))

    @staticmethod
    def fixture():
        rng = torch.Generator().manual_seed(4107)
        q = torch.randn(1, 1, 32, 128, generator=rng).bfloat16()
        k = torch.randn(1, 64, 8, 128, generator=rng).bfloat16()
        # Identical bytes at two indices must still yield two independent audits.
        pipe, p, _, totals, hashes = simulate(q.repeat(2, 1, 1, 1), k.repeat(2, 1, 1, 1), True)
        pipe.sequence_cache = {}
        return pipe, p, totals, hashes

    def test_nested_batches_and_mutated_graph_buffers(self):
        pipe, p, totals, hashes = self.fixture()
        first = replace(
            p,
            a=p.a[:1],
            b=p.b[:1],
            proofs=p.proofs[:1],
            ready=replace(p.ready, keys=p.ready.keys[:1], x=p.ready.x[:1], y=p.ready.y[:1]),
        )
        self.assertEqual(replay.audit(pipe, first, totals[:1], hashes[:1], 1, 64)["reused_tiles"], 0)

        def check(**kwargs):
            result = replay.audit(pipe, p, totals, hashes, 1, 64, **kwargs)
            self.assertEqual(result["tiles_checked"], 2)
            self.assertEqual(result["matched_admissible"] + result["rejected"], 2)
            return result["reused_tiles"]

        self.assertEqual(check(), 1)
        self.assertEqual(check(), 2)
        for operand in (p.ready.x, p.ready.y):
            operand[1, 0, 0] += 1
            self.assertEqual(check(), 1)
            operand[1, 0, 0] -= 1
            self.assertEqual(check(), 2)
        self.assertEqual(check(valid_length=13), 0)
        self.assertEqual(check(valid_length=13), 2)
        with self.assertRaisesRegex(RuntimeError, "fold/hash mismatch"):
            replay.audit(pipe, p, totals, hashes ^ 1, 1, 64)
        p.proofs[1][0][0, 0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "encoding differs"):
            check()

    def test_exact_snapshots_and_bounded_storage(self):
        pipe, p, totals, hashes = self.fixture()
        with patch.object(replay, "_MAX_CACHE_ENTRIES", 1):
            for hits in (0, 1, 1):
                out = replay.audit(pipe, p, totals, hashes, 1, 64)
                self.assertEqual(out["reused_tiles"], hits)
                self.assertEqual(len(pipe.sequence_cache), 1)
        # A changed low bit must invalidate the key even when the encoded
        # plane or numerical value (e.g. signed zero) would be unchanged.
        planes = tuple(x.contiguous().view(torch.uint8).numpy() for x in p.proofs[0])
        tensors = [x[0] for x in (p.a, p.b, p.ready.x, p.ready.y, totals)]
        arrays = [*planes, hashes[0].numpy()]

        def snapshot(header=b"header", key=b"key", jackpot=b"jackpot"):
            inputs = (0, header, key, *planes, jackpot, arrays[-1], 1, 64)
            return replay._sequence_key(inputs, 64, 8, tensors)

        prior = snapshot()
        self.assertIsNotNone(prior)
        for field in ("header", "key", "jackpot"):
            self.assertNotEqual(prior, snapshot(**{field: b"changed"}))
        for array in arrays + [t.contiguous().view(torch.uint8).numpy() for t in tensors]:
            array.flat[-1] ^= 1
            self.assertNotEqual(prior, snapshot())
            array.flat[-1] ^= 1
            self.assertEqual(prior, snapshot())
        with patch.object(replay, "_MAX_ENTRY_BYTES", 1):
            self.assertIsNone(snapshot())

    def test_rejections_all_counted_even_with_limited_diagnostics(self):
        pipe, p, _, totals, hashes = simulate(*rank_one("cpu"), True)

        def run():
            return replay.audit(pipe, p, totals, hashes, 16, 128)

        baseline = run()
        self.assertEqual(baseline["rejected"], 32)
        self.assertEqual(baseline["rejections_without_diagnosis"], 0)
        pipe.sequence_cache = {}
        for hits in (0, 32):
            result = run()
            self.assertEqual(result["reused_tiles"], hits)
            self.assertEqual(result["rejected"], baseline["rejected"])
            self.assertEqual(result["matched_causal_qk_macs"], 0)
            self.assertEqual(result["rejections_without_diagnosis"], 20)
            self.assertEqual(sum(result["rejection_reasons"].values()), 32)
            self.assertEqual(result["all_failed_checks"]["unpredictable summands"], 12)

    def test_mixed_replay_retains_zero_credit_for_a_mismatch(self):
        pipe, p, totals, hashes = self.fixture()
        self.assertEqual(replay.audit(pipe, p, totals, hashes, 1, 64)["matched_admissible"], 2)
        # Keep the internal GPU hash consistent with a changed accumulator.
        # The independent proof must still detect and exclude that sequence.
        totals[1, 0, 0] += 1
        changed = ticket(totals[1], p.ready.keys[1].numpy().tobytes())
        hashes[1, 0, 0] = torch.tensor(list(changed), dtype=torch.uint8)
        pipe.diagnose_mismatch = True
        for hits in (1, 2):
            result = replay.audit(pipe, p, totals, hashes, 1, 64)
            self.assertEqual(result["reused_tiles"], hits)
            self.assertEqual(result["mismatched_tiles"], 1)
            self.assertEqual(result["matched_qk_fraction"], 0.5)
            self.assertEqual(result["mismatch_details"][0]["sequence"], 1)
        pipe.diagnose_mismatch = False
        with self.assertRaisesRegex(RuntimeError, "GPU digest differs"):
            replay.audit(pipe, p, totals, hashes, 1, 64)

    def test_chunk_coverage_and_balance(self):
        for count in range(1, 9):
            for tiles in (1, 2, 16, 32, 256):
                chunks = replay._ranges(tiles, 12, count)
                self.assertEqual([t for a, b in chunks for t in range(a, b)], list(range(tiles)))
                sizes = [b - a for a, b in chunks]
                self.assertGreater(min(sizes), 0)
                self.assertLessEqual(max(sizes) - min(sizes), 1)
                if tiles >= 12:
                    self.assertEqual(len(chunks) * count % 12, 0)
        self.assertEqual(len(replay._ranges(256, 12, 8)), 3)
