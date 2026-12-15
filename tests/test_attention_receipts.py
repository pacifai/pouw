import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from miner_base.commitment import commit_planes
from miner_base.protocol import Device, MiningConfiguration, a_keys, commitment_keys, noise_seed_b

from pouw.upstream import GPU_FORMAT, EncodedMatrix, Target, TileShape
from pouw.upstream.attention_dynamic import PreparedB, build_local_receipt
from pouw.upstream.attention_reference import Product
from pouw.upstream.proofs import CommittedProduct
from pouw.verifier.jobs import JobIssuer


class DynamicReceiptTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.job = JobIssuer(
            Target.for_win_probability(0.5, 1024), interval_s=60, max_age_s=60, weights_key_interval_s=300
        ).current()
        rng = np.random.default_rng(7)
        self.a = EncodedMatrix.encode(rng.standard_normal((64, 1024), dtype=np.float32))
        self.b = EncodedMatrix.encode(rng.standard_normal((64, 1024), dtype=np.float32))
        config = MiningConfiguration(device=Device.HOPPER, common_dim=1024, rank=32, tile_rows=4, tile_cols=64)
        key_a, key_b = commitment_keys(self.job.header.raw, self.job.weights_keys[0].raw)
        comm_a = commit_planes(self.a.planes(), key_a, config.a_hash_id)
        comm_b = commit_planes(self.b.planes(), key_b, config.b_hash_id)
        seed_b = noise_seed_b(comm_b.digest, key_b, config.p_b(64))
        gpu_job = SimpleNamespace(
            incomplete_header_bytes=self.job.header.raw, parent_header=self.job.weights_keys[0].raw
        )
        self.prepared = PreparedB(gpu_job, config, key_a, key_b, seed_b, *self.b.planes(), None)
        codes, scales = self.a.planes()
        self.hit = SimpleNamespace(
            codes=codes,
            scales=scales,
            tile_row=0,
            tile_column=0,
            commitment_hash_A=a_keys(comm_a.digest, seed_b, key_a, config.p_a(64)).jackpot_key,
        )
        self.product = Product("qk", 0, 0, 64, 64, 64, 1024, 12345)

    def test_receipt_is_byte_identical_to_existing_v4_builder(self):
        receipt = build_local_receipt(self.product, self.prepared, self.hit)
        fmt = replace(GPU_FORMAT, tile=TileShape(4, 64))
        expected = CommittedProduct(self.job.header, self.job.weights_keys, self.a, self.b, format=fmt).proof(0, 0)
        self.assertEqual(receipt.proof.encode(), expected.encode())
        self.assertEqual((receipt.upstream_wins, receipt.reason), expected.wins(self.job.header))
        self.assertEqual(receipt.accepted_credit, 0)

    def test_changed_owned_b_is_rejected(self):
        changed = self.prepared.codes.clone()
        changed[0, 0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "B snapshot"):
            build_local_receipt(self.product, replace(self.prepared, codes=changed), self.hit)

    def test_changed_owned_a_is_rejected(self):
        self.hit.codes = self.hit.codes.clone()
        self.hit.codes[0, 0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "A snapshot"):
            build_local_receipt(self.product, self.prepared, self.hit)


if __name__ == "__main__":
    unittest.main()
