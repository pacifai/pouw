"""Dense archive identity and independent causal replay tests."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from pouw.upstream import JobHeader, WeightsKey

from .analyze_prep_sweep import REVISION, load_index
from .noise_regression import A_HEADER, B_HEADER
from .scale_replay import N, check, run
from .test_hopper import simulate


class ArchivedPrefill(unittest.TestCase):
    @staticmethod
    def record():
        gen = torch.Generator().manual_seed(4107)
        q = torch.randn(1, 128, 32, 128, generator=gen).bfloat16()
        k = torch.randn(1, 128, 8, 128, generator=gen).bfloat16()
        with (
            patch.object(JobHeader, "new", return_value=JobHeader(bytes.fromhex(A_HEADER))),
            patch.object(WeightsKey, "new", return_value=WeightsKey(bytes.fromhex(B_HEADER))),
        ):
            _, p, _, _, hashes = simulate(q, k, True)
        return b"".join(t.view(torch.uint8).numpy().tobytes() for t in (*p.proofs[0], p.ready.keys, hashes))

    def test_causal_and_dense_openings(self):
        data = self.record()
        item = (0, data, hashlib.sha256(data).hexdigest())
        for causal, count in ((False, 256), (True, 192)):
            result = check(item, causal_only=causal)
            self.assertEqual(result["checked"], count)
            self.assertEqual(result["accepted"], count)
            self.assertEqual(result["matched"], 8256 * 4096)

        # Authenticate the old dense bytes even in positions that are later removed.
        changed = bytearray(data)
        changed[-8192 + 32] ^= 1
        with self.assertRaisesRegex(ValueError, "changed proof record"):
            check((0, changed, item[2]), causal_only=True)

        # At token 64 the second key tile contains exactly one visible key.
        changed = bytearray(data)
        changed[-8192 + 64 * 64 + 32] ^= 1
        with self.assertRaises(RuntimeError):
            check((0, changed, hashlib.sha256(changed).hexdigest()), causal_only=True)

    def test_manifest_cannot_choose_replay_digest(self):
        prompts, pinned = load_index()
        rows = [
            dict(event="design", a_header=A_HEADER, b_header=B_HEADER, model={"download_commit": REVISION}),
            dict(event="timing", batch=32, prompts=prompts),
            dict(event="pending", batch=32, layer=0, sha256=[pinned[0, i]["sha256"] for i in range(32)]),
        ]
        rows[2]["sha256"][0] = hashlib.sha256(bytes(N)).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with (path / "00.bin").open("wb") as f:
                f.truncate(N * 32)
            (path / "capture.jsonl").write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "pinned replay vectors"):
                run(path, causal_only=True, sequences=1, workers=1)

    def test_bad_prefix_length(self):
        for size in (0, 33, True):
            with self.assertRaises(ValueError):
                run(".", causal_only=True, sequences=size)
