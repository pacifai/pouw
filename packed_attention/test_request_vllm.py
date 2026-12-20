import unittest
from types import SimpleNamespace

import numpy as np
import torch
from miner_base.protocol import a_keys, commitment_keys, noise_seed_b

from pouw.upstream import CommittedProduct, EncodedMatrix

from .hopper import hadamard_pair
from .integrated import EXPECTED, diagnostic_job
from .isolated import child, public_padding
from .request_audit import opening, product
from .request_ops import NAMES, STEPS, B, banks, coords, counts, guard, plan, value_inputs
from .request_vllm import Run, compare


class Requests(unittest.TestCase):
    def test_qkv_order(self):
        from .request_ops import spread_channels

        order, undo = spread_channels(6144, "cpu")
        self.assertTrue(torch.equal(order[undo], torch.arange(6144)))
        self.assertGreaterEqual(min(len(x.unique()) for x in (order // 128).view(-1, 64)), 47)
        x, w = torch.randn(21, 17), torch.randn(6144, 17)
        self.assertTrue(torch.equal((x @ w[order].T)[:, undo], x @ w.T))

    def test_plans(self):
        self.assertEqual(len(plan(0)), 200)
        self.assertEqual(len(plan(1)), 264)
        self.assertEqual(counts(0)["projections"], 14293651161088)
        self.assertEqual(counts(0)["head"], 16 * 4096 * 128256)
        self.assertEqual(counts(0)["qk"], 17314086912)
        self.assertEqual(counts(3)["pv"], 16 * 4096 * 32 * 131)
        self.assertEqual(
            len({coords(s, g, i) for s in range(STEPS) for g in range(1 + int(s > 0)) for i in range(B)}), 272
        )
        for step in (0, 8):
            records = {}

            def obj(*shape):
                return SimpleNamespace(shape=shape)

            for tag, lane in plan(step):
                p = EXPECTED[tag]
                att = p.name in NAMES
                m = 4 if step or p.name == "head" else (512 if att else 128)
                records[tag, lane] = SimpleNamespace(
                    codes=obj(B, m, p.k),
                    scales=obj(B, m, p.k // 8),
                    owners=obj(B, 32),
                    hashes=obj(B, m // 4, p.n // 64, 32),
                    other=(obj(B, 128, 1024), obj(B, 128, 128), obj(B, m, 128)) if att else None,
                )
            self.assertEqual(guard(step, records), counts(step))
            records.pop((1, 0))
            self.assertRaises(RuntimeError, guard, step, records)

    def test_decode_math(self):
        torch.manual_seed(361)
        for step in (1, 8):
            q, k, v = (
                torch.randn(B, t, h, 128, dtype=torch.bfloat16) for t, h in [(1, 32), (128 + step, 8), (128 + step, 8)]
            )

            def repeat(t):
                return t.repeat_interleave(4, 2).transpose(1, 2).float()

            def dot(a, b):
                return a.transpose(1, 2).float() @ repeat(b).transpose(-1, -2)

            gold = (dot(q, k) * 128**-0.5).softmax(-1) @ repeat(v)
            parts = list(banks(step, k, v, public_padding("cpu")))
            for lane, (_, values, n) in enumerate(parts):
                self.assertTrue(torch.equal(values[:, :n], v[:, lane::2]))
                self.assertTrue(
                    torch.equal(values[:, n:], public_padding("cpu")[: 128 - n].flip(0)[None].expand(B, -1, -1, -1))
                )
            scores = torch.cat([dot(q, kk)[..., :n] for kk, vv, n in parts], -1)
            probs = (scores * 128**-0.5).softmax(-1).split([n for kk, vv, n in parts], -1)
            basis = hadamard_pair(211, 212).bfloat16()
            operands = value_inputs(probs, parts, basis)
            self.assertEqual(len(operands), 2)
            y = sum(dot(a, b) for a, b in operands) * 0.5
            self.assertLess((gold - y).norm() / gold.norm(), 0.02)

    def test_two_bank_identity(self):
        # Each sign is exact in BF16. Paired live positions and padding
        # must cancel all cross terms for every decode context.
        pad = public_padding("cpu")
        basis = hadamard_pair(211, 212).bfloat16()
        for step in range(1, 9):
            v = torch.cat((pad, -pad[:step])).unsqueeze(0).expand(B, -1, -1, -1)
            parts = list(banks(step, v, v, pad))
            for index in (0, 1, 127 + step):
                p = torch.zeros(B, 32, 1, 128 + step)
                p[..., index] = 1
                pairs = value_inputs([p[..., ::2], p[..., 1::2]], parts, basis)
                out = (
                    sum(
                        a.float().transpose(1, 2) @ b.float().repeat_interleave(4, 2).permute(0, 2, 3, 1)
                        for a, b in pairs
                    )
                    * 0.5
                )
                target = v[:, index].float().repeat_interleave(4, 1).unsqueeze(2)
                torch.testing.assert_close(out, target, atol=0, rtol=0)

    def test_proof_cpu(self):
        key, master = diagnostic_job()[1]
        rng = np.random.default_rng(3)

        def data(m):
            return EncodedMatrix(
                rng.integers(-120, 120, (m, 1024), dtype=np.int8), np.full((m, 128), 0x3E00, dtype=np.uint16)
            )

        w = data(128)
        cached = None
        for step, m in [(0, 128), (1, 4)]:
            h = child(master, 1, coords(step, 0, 2))
            a = data(m)
            ref = CommittedProduct(h, (key,), a, w)
            cfg = ref._config
            ka, kb = commitment_keys(h.raw, key.raw)
            seed = noise_seed_b(ref._b_tree.commitment.digest, kb, cfg.p_b(128))
            owner = a_keys(ref._a_tree.commitment.digest, seed, ka, cfg.p_a(m)).jackpot_key
            cached = product(
                master, key, 1, step, 0, 2, a.codes, a.scales, w, np.frombuffer(owner, dtype=np.uint8), cached
            )
            digest, err = ref.proof(m - 4, 64).tile_hash(h)
            self.assertFalse(err)
            self.assertIsNotNone(digest)
            hashes = np.zeros((m // 4, 2, 32), np.uint8)
            hashes[-1, 1] = np.frombuffer(digest, dtype=np.uint8)
            self.assertIsNone(opening(cached, owner, hashes, m // 4 - 1, 1))
            hashes[-1, 1, 5] ^= 1
            self.assertRaises(ValueError, opening, cached, owner, hashes, m // 4 - 1, 1)

    def test_peers(self):
        def frame():
            r = SimpleNamespace(owners=torch.zeros((B, 32)), hashes=torch.zeros((B, 1, 2, 32)))
            return Run(frames=[{(1, 0): r}] * STEPS, logits=[torch.zeros(B, 3)] * STEPS)

        a, b = frame(), frame()
        b.frames[0][1, 0].hashes[-1, 0, 0, 0] = 1
        compare(a, b, 15)
        self.assertRaises(RuntimeError, compare, a, b)
