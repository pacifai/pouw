"""Offline regression tests for the benchmark, using pinned Pearl's CPU replay."""

import unittest
from types import SimpleNamespace

import torch
from miner_base.protocol import (
    Device,
    a_keys,
    commitment_keys,
    noise_line_key,
    noise_seed_b,
)
from vllm_miner import b_prepare_cpu as bp

from pouw.upstream import CommittedProduct, EncodedMatrix
from pouw.upstream.job_header import JobHeader, WeightsKey

from .audit import audit
from .benchmark import accuracy, cases, native_qk, readout, softmax
from .hopper import Prepared, Ready, pack, recover, unpack
from .packed_qk import fp8window, prepared, ticket


def simulate(q, k, balance):
    a, b, sa, sb = pack(q, k, balance)
    key = WeightsKey.new(None, 0x207FFFFF, 1800000000)
    header = JobHeader.new(key, 0x207FFFFF, 1800000001)
    ka, kb = commitment_keys(header.raw, key.raw)
    operands, planes, locals_, totals, hashes = [], [], [], [], []
    for ai, bi in zip(a, b, strict=True):
        ca, cb = EncodedMatrix.encode(ai), EncodedMatrix.encode(bi)
        planes.append((*ca.planes(), *cb.planes()))
        p = CommittedProduct(header, (key,), ca, cb)
        cfg = p._config
        seed = noise_seed_b(p._b_tree.commitment.digest, kb, cfg.p_b(len(bi)))
        keys = a_keys(p._a_tree.commitment.digest, seed, ka, cfg.p_a(len(ai)))
        nb = noise_line_key(seed)
        f1, f2 = (bp._lines(nb, label, 1024).T.contiguous() for label in (bp.LABEL_F1, bp.LABEL_F2))
        e1 = bp._lines(keys.noise_line_key, bytes((0, 0)), len(ai))
        e2 = bp._lines(nb, bp.LABEL_E2, len(bi))
        x, u, alpha = prepared(ca, e1, f2, f1, bp.ARITHMETIC[Device.HOPPER])
        y, v, gamma = prepared(cb, e2, f1, f2, bp.ARITHMETIC[Device.HOPPER])
        operands.append(
            (
                x,
                y,
                u.bfloat16(),
                v.bfloat16(),
                alpha[:, 0],
                gamma[:, 0],
                f1,
                f2,
                torch.tensor(list(keys.jackpot_key), dtype=torch.uint8),
            )
        )
        windows = torch.stack([fp8window(x[:, j : j + 128], y[:, j : j + 128]) for j in range(0, 1024, 128)])
        total = torch.zeros_like(windows[0])
        for window in windows:
            total += window
        digests = [list(ticket(total[i : i + 4, j : j + 64], keys.jackpot_key)) for i, j in p.tile_corners()]
        hashes.append(torch.tensor(digests, dtype=torch.uint8).reshape(len(ai) // 4, len(bi) // 64, 32))
        totals.append(total)
        locals_.append(windows)
    ready = Ready(*(torch.stack(t) for t in zip(*operands, strict=True)))
    fixture = SimpleNamespace(keys=(ka, kb), header=header, key=key, cfg=cfg)
    return (
        fixture,
        Prepared(ready, sa, sb, a, b, planes),
        torch.stack(locals_),
        torch.stack(totals),
        torch.stack(hashes),
    )


class Replay(unittest.TestCase):
    def test_prep_ab(self):
        from .fidelity import compare_logits
        from .prep_ab import CASES, compare_prepared, fork_cache

        self.assertEqual(len(set(CASES)), 12)
        q, k, _ = self.inputs(1, 1, 128)
        _, p, *_ = simulate(q, k, True)
        import copy

        other = copy.deepcopy(p)
        compare_prepared(p, other, "offline")
        other.ready.keys[0, 0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "keys"):
            compare_prepared(p, other, "offline")
        cache = SimpleNamespace(layers=[SimpleNamespace(keys=q)])
        step = fork_cache(cache)
        step.layers[0].keys = torch.cat([q, q], 1)
        self.assertEqual(cache.layers[0].keys.shape[1], 1)
        logits = torch.tensor([[[0.0, 1.0]]])
        result = compare_logits(logits, logits, torch.tensor([[0, 1]]))
        self.assertEqual(result["actual_top1_accuracy"], 1)

    def test_rotation(self):
        from .hopper import hadamard_pair
        from .parallel_audit import audit as parallel
        from .rotation import PAIRS, rank_one

        q, k = rank_one("cpu")
        self.assertEqual(float(k.float().mean(1).abs().max()), 0)
        reference = native_qk(q.float(), k.float())
        for seeds in PAIRS:
            r = hadamard_pair(*seeds)
            self.assertTrue(torch.equal(native_qk(q.float() @ r, k.float() @ r), reference))
        r = hadamard_pair().bfloat16()
        pipe, p, _, total, hashes = simulate(q @ r, k @ r, True)
        result = parallel(pipe, p, total, hashes, 16, 128)
        self.assertEqual(result["tiles_checked"], 32)
        self.assertEqual(result["executed_qk_fraction"], 1.0)
        self.assertEqual(result["rejected"], result["all_failed_checks"]["unpredictable summands"])
        self.assertGreater(result["rejected"], 0)

    def test_key_centering(self):
        q, k, _ = self.inputs(2, 16, 128)
        ref = softmax(native_qk(q.float(), k.float()))
        k0 = k.float() - k.float().mean(1, keepdim=True)
        torch.testing.assert_close(softmax(native_qk(q.float(), k0)), ref, atol=1e-6, rtol=1e-5)

    def test_token_accuracy(self):
        from .fidelity import compare_logits

        ids = torch.tensor([[0, 1, 0, 1]])
        ref = torch.tensor([[[0.0, 3.0], [2.0, 1.0], [0.0, 3.0], [2.0, 1.0]]])
        same = compare_logits(ref, ref.clone(), ids)
        self.assertEqual(same["predictions"], 3)
        self.assertEqual(same["agreement_top1"], 1.0)
        self.assertEqual(same["actual_top1_accuracy"], 1.0)
        self.assertEqual(same["delta_nll_nats"], 0.0)
        wrong = compare_logits(ref, -ref, ids)
        self.assertEqual(wrong["actual_top1_accuracy"], 0.0)
        self.assertGreater(wrong["mean_kl_nats"], 0.0)

    def inputs(self, batch, q, n):
        torch.manual_seed(2026)
        return tuple(torch.randn(*s).bfloat16() for s in ((batch, q, 32, 128), (batch, n, 8, 128), (batch, n, 8, 128)))

    def test_unpack_and_causal_reference(self):
        q, k, v = self.inputs(2, 16, 64)
        for balance in (True, False):
            a, b, sa, sb = pack(q, k, balance)
            heads = torch.einsum("bmhd,bnhd->bhmn", a.float().view(2, 64, 8, 128), b.float().view(2, 64, 8, 128))
            if balance:
                heads *= sa[..., None] * sb[:, :, None]
            ref = native_qk(q.float(), k.float())
            torch.testing.assert_close(unpack(heads), ref)
            p = softmax(ref)
            self.assertEqual(float(p[0, :, 0, 49:].abs().max()), 0)
            expected = torch.einsum("bhts,bshd->bhtd", p, v.float().repeat_interleave(4, 2))
            torch.testing.assert_close(readout(p, v.float()), expected)

    def test_openings_and_accuracy(self):
        for batch, t, n in [(2, 1, 128), (1, 16, 64)]:
            q, k, v = self.inputs(batch, t, n)
            pipe, p, windows, total, hashes = simulate(q, k, True)
            pred = recover(p.ready, windows, p.sa, p.sb)
            metrics = accuracy(q, k, v, pred)
            self.assertLess(metrics["score_relative_l2"], 0.09)
            self.assertEqual(len(metrics["per_head_output_relative_l2"]), 32)
            result = audit(pipe, p, total, hashes, t, n)
            self.assertEqual(result["executed_qk_fraction"], 1)
            self.assertEqual(result["tiles_checked"], batch * t * (n // 64))
            self.assertGreater(result["matched_admissible"], 0)
            self.assertEqual(result["useful_causal_qk_macs"], batch * 4096 * sum(range(n - t + 1, n + 1)))
            with self.assertRaisesRegex(RuntimeError, "fold/hash mismatch"):
                audit(pipe, p, total, hashes ^ 1, t, n)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                audit(pipe, p, total, hashes[:, :, :-1], t, n)
            p.proofs[0][0][0, 0] ^= 1
            with self.assertRaisesRegex(RuntimeError, "encoding differs"):
                audit(pipe, p, total, hashes, t, n)

    def test_shapes_and_cases(self):
        self.assertEqual({c.batch for c in cases("full") if c.queries == 1}, {1, 2, 4, 8, 16, 32, 64})
        with self.assertRaises(ValueError):
            pack(*self.inputs(1, 1, 63)[:2])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
