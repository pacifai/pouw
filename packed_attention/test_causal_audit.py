"""Exhaustive CPU openings for the fixed causal prefill grid."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import torch

from pouw.upstream.proofs import Proof

from . import parallel_audit as parallel
from .audit import _accounting, audit, check_launch
from .causal_prefill import PREFILL, CausalPrefill, snapshot
from .packed_qk import ticket
from .test_hopper import simulate


class CausalAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = torch.Generator().manual_seed(4107)
        q = torch.randn(1, 128, 32, 128, generator=g).bfloat16()
        k = torch.randn(1, 128, 8, 128, generator=g).bfloat16()
        with patch("pouw.upstream.job_header.os.urandom", np.random.default_rng(4107).bytes):
            cls.pipe, cls.p, _, cls.full, cls.digests = simulate(q, k, True)
        # The simulator expands FP8 to FP32. Restore the graph's actual cache footprint.
        cls.p.ready.x = cls.p.ready.x.to(torch.float8_e4m3fn)
        cls.p.ready.y = cls.p.ready.y.to(torch.float8_e4m3fn)

    def setUp(self):
        self.total, self.hashes = self.full.clone(), self.digests.clone()
        self.total[:, :256, 64:] = 0
        self.hashes[:, :64, 1] = 0
        self.pipe.sequence_cache = {}
        self.pipe.diagnose_mismatch = True
        executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.enterContext(patch.object(parallel, "_pool", return_value=(executor, 8)))

    def run_check(self, fn):
        return fn(self.pipe, self.p, self.total, self.hashes, 128, 128, causal_only=True)

    def test_live_snapshot_survives_graph_buffer_reuse(self):
        from pouw.prover.packed_qk import PackedQKCommitter
        from pouw.upstream import Target
        from pouw.verifier.jobs import Job

        job = Job(self.pipe.header, Target.from_bits(0x207FFFFF), 1800000001, (self.pipe.key,)).message()
        self.assertTrue(PREFILL.causal and PREFILL.overlap and PREFILL.center)
        planes = [tuple(t.clone() for t in self.p.proofs[0])]
        products, slots = snapshot(job, planes, self.hashes)
        expected = self.hashes[0, 64, 1].numpy().tobytes()
        for t in planes[0]:
            t.zero_()
        self.hashes.zero_()
        sender = PackedQKCommitter(job, products, slots)
        self.assertEqual(sender.commitment.tiles, 192)
        self.assertEqual(products[0].proof(256, 64).tile_hash(job.header)[0], expected)
        self.assertEqual(slots[0][129 * 32 : 130 * 32], expected)
        prefill = CausalPrefill(job)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            prefill.committer()
        with self.assertRaisesRegex(ValueError, "in order"):
            prefill(1, None, None, None)
        with self.assertRaisesRegex(ValueError, "unpadded"):
            prefill(0, self.total, self.total, self.total)
        with self.assertRaisesRegex(ValueError, "masked"):
            snapshot(job, self.p.proofs, self.digests)

    def test_exact_openings_accounting_and_reuse(self):
        serial = self.run_check(audit)
        first = self.run_check(parallel.audit)
        cached = self.run_check(parallel.audit)
        self.assertEqual((first["reused_tiles"], cached["reused_tiles"]), (0, 192))
        for result in (serial, first, cached):
            self.assertEqual(result["tiles_checked"], 192)
            self.assertEqual(result["matched_admissible"], 192)
            self.assertEqual(result["rectangular_tiles"], 256)
            self.assertEqual(result["omitted_tiles"], 64)
            self.assertEqual(result["physical_tensor_core_macs"] * 512, 25_769_803_776)
            self.assertEqual(result["matched_causal_qk_macs"] * 512, 17_314_086_912)
            self.assertEqual(result["causal_overcompute_macs"] * 512, 8_455_716_864)
            self.assertEqual(result["omitted_macs"] * 512, 8_589_934_592)
            self.assertEqual(result["padding_macs"], 0)
            self.assertEqual(result["remote_accepted_macs"], 0)
        with self.assertRaisesRegex(RuntimeError, "fold/hash"):
            parallel.audit(self.pipe, self.p, self.total, self.hashes, 128, 128)
        dense = parallel.audit(self.pipe, self.p, self.full, self.digests, 128, 128)
        self.assertEqual(dense["tiles_checked"], 256)
        self.assertEqual(dense["reused_tiles"], 0)
        self.assertEqual(dense["matched_causal_qk_macs"], first["matched_causal_qk_macs"])
        self.assertEqual(dense["physical_tensor_core_macs"], 512 * 128 * 1024)

    def test_geometry_and_slot_validation(self):
        key = self.p.ready.keys
        for total, hashes, keys in (
            (self.total[:, :256], self.hashes[:, :64], key),
            (self.total, self.hashes, key[:0]),
            (self.total, self.hashes, key.int()),
            (self.total, self.hashes[:, :, :1], key),
            (self.total.double(), self.hashes, key),
        ):
            with self.assertRaises(ValueError):
                check_launch(total, hashes, keys, causal_only=True)
        with self.assertRaises(ValueError):
            parallel.audit(self.pipe, self.p, self.total, self.hashes, 128, 128, causal_only=True, valid_length=127)
        with self.assertRaisesRegex(RuntimeError, "omitted"):
            check_launch(self.full, self.digests, key, causal_only=True)
        self.total[0, 255, 64] = -0.0
        with self.assertRaisesRegex(RuntimeError, "omitted"):
            self.run_check(audit)
        self.total[0, 255, 64] = 0.0
        self.hashes[0, 63, 1, 0] = 1
        with self.assertRaisesRegex(RuntimeError, "omitted"):
            self.run_check(parallel.audit)

    def test_missing_mixed_tile_and_forged_digest(self):
        # Query 64 has only one visible key in the right tile. It must still open.
        self.total[0, 256:260, 64:] = 0
        self.hashes[0, 64, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "fold/hash"):
            self.run_check(audit)
        raw = ticket(self.total[0, 256:260, 64:], self.p.ready.keys[0].numpy().tobytes())
        self.hashes[0, 64, 1] = torch.tensor(list(raw), dtype=torch.uint8)
        check_launch(self.total, self.hashes, self.p.ready.keys, causal_only=True)
        for fn in (audit, parallel.audit):
            with self.assertRaisesRegex(RuntimeError, "digest differs"):
                self.run_check(fn)
        self.assertFalse(self.pipe.sequence_cache)

    def test_no_partial_policy_credit(self):
        with patch.object(Proof, "tile_hash", return_value=(None, "")):
            for fn in (audit, parallel.audit):
                with self.assertRaisesRegex(RuntimeError, "policy rejected"):
                    self.run_check(fn)
        self.assertFalse(self.pipe.sequence_cache)

    def test_rejection_census_still_fails(self):
        with (
            patch.object(Proof, "tile_hash", return_value=(None, "")),
            patch("pearl_mining.diagnose_jackpot_policy_v4", return_value="synthetic rejection"),
        ):
            with self.assertRaises(parallel.PolicyRejection) as caught:
                parallel.audit(self.pipe, self.p, self.total, self.hashes, 128, 128, causal_only=True, census=True)
        self.assertEqual(caught.exception.report["tiles"], 192)
        self.assertEqual(caught.exception.report["admitted"], 0)
        self.assertFalse(self.pipe.sequence_cache)

    def test_decode_padding_separate_from_mask(self):
        a = _accounting(1, 1, 128, 100, 8, causal_only=False)
        self.assertEqual(a["padding_macs"], (8 * 128 - 4 * 100) * 1024)
        self.assertEqual(a["causal_overcompute_macs"], 0)
        self.assertEqual(a["omitted_tiles"], 0)
        with self.assertRaises(ValueError):
            _accounting(1, 1, 128, 100, 8, causal_only=True)
