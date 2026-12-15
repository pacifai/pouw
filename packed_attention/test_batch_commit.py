"""Plane roots, v4 key derivation and isolation across independent sequences."""

import ctypes
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from . import batch_commit as bc

PA = struct.pack("<IBI", 512, 3, 4)
PB = struct.pack("<IHBBIBIH", 1024, 32, 0, 0, 128, 3, 64, 0)
PLANE_BYTES = (512 * 1024, 128 * 1024, 128 * 1024, 32 * 1024)


def reference(data, ka, kb):
    from blake3 import blake3

    def digest(value, key=None):
        return blake3(value, key=key).digest() if key else blake3(value).digest()

    pos = 0
    roots = []
    for size, key in zip(PLANE_BYTES, (ka, ka, kb, kb), strict=True):
        roots.append(digest(data[pos : pos + size], key))
        pos += size
    ha = digest(roots[0] + roots[1], ka)
    hb = digest(roots[2] + roots[3], kb)
    sb = digest(hb + kb + PB, digest(b"pearl/v4/FP8/seed-B"))
    sa = digest(ha + sb + ka + PA, digest(b"pearl/v4/FP8/seed-A"))
    nb = digest(b"pearl/v4/FP8/noise-line", sb)
    na = digest(b"pearl/v4/FP8/noise-line", sa)
    jackpot = digest(b"pearl/v4/FP8/jackpot", sa)
    return b"".join([*roots, sb, nb, sa, na, jackpot])


# Host counterpart to the two warp reductions. Each parent always consumes
# sibling subtrees in left-to-right order. The counter restarts per plane.
_TEST = r"""
CV reduce_nodes(CV *v,unsigned n,CV key,bool root) {
    for(unsigned s=1;s<n;s*=2)
        for(unsigned i=0;i<n;i+=2*s)
            v[i]=parent_cv(v[i],v[i+s],key,root && 2*s==n);
    return v[0];
}
extern "C" void test_commit(const uint32_t *data,const uint8_t *ka,const uint8_t *kb,
        const uint8_t *pa,const uint8_t *pb,uint8_t *out) {
    CV scratch[25];
    const unsigned off[4]={0,512,640,768};
    for(unsigned g=0;g<25;++g) {
        unsigned p=plane_id(g);
        CV key=key_cv(p<2 ? ka : kb);
        CV leaves[32];
        for(unsigned i=0;i<32;++i) {
            unsigned chunk=(g-first_group(p))*32+i;
            leaves[i]=leaf_cv(data+(off[p]+chunk)*256,key,chunk);
        }
        scratch[g]=reduce_nodes(leaves,32,key,p==3);
    }
    for(unsigned p=0;p<4;++p) {
        CV root=reduce_nodes(scratch+first_group(p),group_count(p),key_cv(p<2 ? ka : kb),true);
        memcpy(out+32*p,root.w,32);
    }
    finalize_one(ka,kb,pa,pb,out,out+32,out+64,out+96,out+128,out+160,out+192);
}
"""


def host_commit(compiler, tmp):
    src = Path(tmp) / "commit.cpp"
    so = src.with_suffix(".dylib" if sys.platform == "darwin" else ".so")
    src.write_text(
        "#include <cstdint>\n#include <cstring>\n#define __device__\n#define __forceinline__ inline\n"
        + bc._DEVICE
        + _TEST
    )
    subprocess.run([compiler, "-std=c++20", "-O3", "-fPIC", "-shared", str(src), "-o", str(so)], check=True)
    fn = ctypes.CDLL(str(so)).test_commit
    fn.argtypes = [ctypes.c_void_p] * 6
    fn.restype = None
    return fn


class OfflineCommit(unittest.TestCase):
    def test_planes_and_transcript(self):
        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            self.skipTest("needs C++20")
        with tempfile.TemporaryDirectory(prefix="packed-cv-") as tmp:
            fn = host_commit(compiler, tmp)
            gen = random.Random(318)
            for data in (bytes(sum(PLANE_BYTES)), gen.randbytes(1024) * 800, gen.randbytes(sum(PLANE_BYTES))):
                ka, kb = gen.randbytes(32), gen.randbytes(32)
                output = ctypes.create_string_buffer(288)
                fn(data, ka, kb, PA, PB, output)
                self.assertEqual(output.raw, reference(data, ka, kb))


@unittest.skipUnless(os.environ.get("PACKED_COMMIT_GPU_TEST") == "1", "explicit GPU opt-in")
class CudaCommit(unittest.TestCase):
    @staticmethod
    def inputs(batch):
        import torch
        from miner_base.protocol import Device, commitment_keys
        from vllm_miner.mining_config import mining_configuration

        from .noise_regression import A_HEADER, B_HEADER

        gen = torch.Generator().manual_seed(11223)
        cfg = mining_configuration(1024, 128, device=Device.HOPPER)
        if cfg.p_a(512) != PA or cfg.p_b(128) != PB:
            raise ValueError("protocol changed")
        keys = commitment_keys(bytes.fromhex(A_HEADER), bytes.fromhex(B_HEADER))
        planes = []
        for n in (512, 128):
            c = torch.randint(-128, 128, (batch, n, 1024), generator=gen, dtype=torch.int8)
            s = torch.rand((batch, n, 128), generator=gen).bfloat16()
            planes.extend((c.cuda(), s.cuda()))
        return (*planes, *(torch.tensor(list(t), device="cuda", dtype=torch.uint8) for t in (*keys, PA, PB)))

    def check_reference(self, inputs, got):
        import torch
        from blake3 import blake3
        from miner_base.protocol import (
            a_keys,
            noise_line_key,
            noise_seed_b,
            operand_digest,
        )

        from .exact_stats import exact_stats

        ac, asc, bcodes, bs, ka, kb, _, _ = inputs
        keya, keyb = (bytes(x.tolist()) for x in (ka, kb))
        planes = [t.cpu().view(torch.uint8).numpy() for t in inputs[:4]]
        result = [t.cpu().numpy() for t in got[:7]]
        for i in range(len(ac)):
            roots = [
                blake3(x[i].tobytes(), key=k).digest() for x, k in zip(planes, (keya, keya, keyb, keyb), strict=True)
            ]
            sb = noise_seed_b(operand_digest(roots[2:], keyb), keyb, PB)
            ak = a_keys(operand_digest(roots[:2], keya), sb, keya, PA)
            expected = (*roots, sb, noise_line_key(sb), ak.to_bytes())
            self.assertEqual(tuple(x[i].tobytes() for x in result), expected)
            for c, s, stats in ((ac, asc, got.a_stats), (bcodes, bs, got.b_stats)):
                ref = torch.empty_like(stats[i])
                exact_stats(c[i], s[i], ref)
                self.assertTrue(torch.equal(stats[i].view(torch.uint8), ref.view(torch.uint8)))

    def test_real_keys_and_odd_warp_count(self):
        inputs = self.inputs(3)
        got = bc.commit(*inputs)
        self.check_reference(inputs, got)

    def test_cuda_graph_isolation(self):
        import torch

        inputs = self.inputs(32)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            warm = bc.commit(*inputs)
        stream.synchronize()
        self.check_reference(inputs, warm)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            got = bc.commit(*inputs)
        # A change to one B scale influences the A key for that same
        # sequence but leaves all other roots, transcripts and stats intact.
        inputs[3][17, 127, -1].add_(2.0)
        g.replay()
        self.check_reference(inputs, got)
        self.assertFalse(torch.equal(got.a_keys[17], warm.a_keys[17]))
        self.assertTrue(torch.equal(got.a_codes_root, warm.a_codes_root))
        for before, after in zip(warm, got, strict=True):
            self.assertTrue(torch.equal(before[:17], after[:17]))
            self.assertTrue(torch.equal(before[18:], after[18:]))

    def test_rejects_truncated_operand(self):
        inputs = self.inputs(2)
        with self.assertRaisesRegex(RuntimeError, "plane"):
            bc.commit(inputs[0][:, :-1].contiguous(), *inputs[1:])
