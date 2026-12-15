"""Offline C++ parity tests; opt-in CUDA/graph tests via PACKED_SEED_GPU_TEST=1."""

import ctypes
import hashlib
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from . import gpu_seed


def vectors():
    rng = random.Random(20261214)
    for size in (0, 1, 18, 19, 20, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 511, 512, 959, 960):
        for _ in range(4):
            key, codes, scales = (rng.randbytes(32) for _ in range(3))
            yield key, codes, scales, rng.randbytes(size)


class OfflineSeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("a C++ compiler is required")
        cls.directory = tempfile.TemporaryDirectory(prefix="pouw-gpu-seed-")
        cls.addClassCleanup(cls.directory.cleanup)
        source = Path(cls.directory.name) / "seed.cpp"
        library = Path(cls.directory.name) / ("seed.dylib" if sys.platform == "darwin" else "seed.so")
        source.write_text(
            "#include <cstdint>\n#define __device__\n#define __forceinline__ inline\n"
            + gpu_seed._DEVICE
            + '\nextern "C" void test_derive(const uint8_t* k, const uint8_t* a, const uint8_t* b, '
            "const uint8_t* p, int n, uint8_t* s, uint8_t* q) { seed_derive_one(k,a,b,p,n,s,q); }\n"
            + 'extern "C" void test_hash(const uint8_t* p, int n, const uint8_t* k, uint8_t* o) '
            "{ seed_hash_chunk(p,n,k,o); }\n"
        )
        subprocess.run(
            [compiler, "-O2", "-std=c++20", "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
            capture_output=True,
            text=True,
        )
        cls.lib = ctypes.CDLL(str(library))
        pointer = ctypes.c_void_p
        cls.lib.test_derive.argtypes = [pointer, pointer, pointer, pointer, ctypes.c_int, pointer, pointer]
        cls.lib.test_derive.restype = None
        cls.lib.test_hash.argtypes = [pointer, ctypes.c_int, pointer, pointer]
        cls.lib.test_hash.restype = None

    def test_protocol_derivation_boundaries(self):
        # SHA256 over 76 seed||noise outputs independently generated with the
        # blake3 package, using the protocol's three hash operations and labels.
        aggregate = hashlib.sha256()
        count = 0
        for key, codes, scales, params in vectors():
            seed, noise = ctypes.create_string_buffer(32), ctypes.create_string_buffer(32)
            self.lib.test_derive(key, codes, scales, params, len(params), seed, noise)
            aggregate.update(seed.raw + noise.raw)
            count += 1
        self.assertEqual(count, 76)
        self.assertEqual(aggregate.hexdigest(), "90de5978a1dd92d45a6a55f3e5b9c9b729f2f10b87cbb590e8b376ff16172913")

    def test_unkeyed_and_keyed_chunk_boundaries(self):
        expected = {
            0: (
                "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
                "73492b19995d71cdb1e9d74decc09809eb732f1b00bc95c27cb15f9dd4d6478f",
            ),
            64: (
                "4c2a5b19726cb915994bece831a3540ed66bc47d81036e991548116cd3cef45e",
                "b5f84955634f4f6846881c0b36e868c55f009f76a5aa640c6086547c1b440eea",
            ),
            1024: (
                "08bec0c9cb4315fafc06e2fe375a6066af606d2c5b17c0902a03b303cc740e57",
                "3d55ff47e5e6c856ac5cbcc95a9820508c8a1659d6f77e08e64588b362a54b4c",
            ),
        }
        for size, digests in expected.items():
            data = bytes((i * 37 + 5) % 256 for i in range(size))
            for key, digest in zip((None, bytes(range(32))), digests, strict=True):
                output = ctypes.create_string_buffer(32)
                self.lib.test_hash(data, size, key, output)
                self.assertEqual(output.raw.hex(), digest)


@unittest.skipUnless(os.environ.get("PACKED_SEED_GPU_TEST") == "1", "explicit GPU opt-in required")
class CudaSeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
            raise unittest.SkipTest("Hopper CUDA device required")
        gpu_seed.warmup()

    def test_single_batch_current_stream_and_graph_replay(self):
        import torch
        from blake3 import blake3

        rng = random.Random(1234)
        label_key = blake3(b"pearl/v4/FP8/seed-B").digest()

        def tensor(data):
            return torch.tensor(list(data), device="cuda", dtype=torch.uint8)

        for batch in (1, 3, 33):
            for size in (0, 19, 64, 960):
                key, params = rng.randbytes(32), rng.randbytes(size)
                codes, scales = rng.randbytes(batch * 32), rng.randbytes(batch * 32)
                shape = (32,) if batch == 1 else (batch, 32)
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    inputs = (
                        tensor(key),
                        tensor(codes).view(shape),
                        tensor(scales).view(shape),
                        tensor(params),
                    )
                    seed, noise = torch.empty_like(inputs[1]), torch.empty_like(inputs[1])
                    gpu_seed.derive_b(*inputs, seed, noise)
                stream.synchronize()

                def check(batch, key, codes, scales, params, seed, noise):
                    expected_seed, expected_noise = bytearray(), bytearray()
                    for row in range(batch):
                        bounds = slice(row * 32, (row + 1) * 32)
                        operand = blake3(codes[bounds] + scales[bounds], key=key).digest()
                        value = blake3(operand + key + params, key=label_key).digest()
                        expected_seed.extend(value)
                        expected_noise.extend(blake3(b"pearl/v4/FP8/noise-line", key=value).digest())
                    self.assertEqual(bytes(seed.flatten().cpu().tolist()), bytes(expected_seed))
                    self.assertEqual(bytes(noise.flatten().cpu().tolist()), bytes(expected_noise))

                check(batch, key, codes, scales, params, seed, noise)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    gpu_seed.derive_b(*inputs, seed, noise)
                # Change values at the same graph-captured addresses, checking
                # that no host-side value cache was used in seed derivation.
                key, params, codes, scales = (
                    rng.randbytes(32),
                    rng.randbytes(size),
                    rng.randbytes(batch * 32),
                    rng.randbytes(batch * 32),
                )
                with torch.cuda.stream(stream):
                    for target, data in zip(inputs, (key, codes, scales, params), strict=True):
                        target.copy_(tensor(data).view(target.shape))
                    graph.replay()
                stream.synchronize()
                check(batch, key, codes, scales, params, seed, noise)

    def test_rejects_alias_and_excess_parameter_length(self):
        import torch

        args = [torch.zeros(32, device="cuda", dtype=torch.uint8) for _ in range(6)]
        args[3] = torch.zeros(19, device="cuda", dtype=torch.uint8)
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            gpu_seed.derive_b(*args[:4], args[0], args[5])
        args[3] = torch.zeros(961, device="cuda", dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "0..960"):
            gpu_seed.derive_b(*args)


if __name__ == "__main__":
    unittest.main()
