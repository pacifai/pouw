"""Patch 0015, as far as a machine without a GPU can run it: the B200's kernel for dense layers.

Stand-ins replace the compiler of the kernels, so the changed function runs as
ordinary Python, once for each thread of each block. What it computes needs a GPU.
"""

import importlib
import importlib.abc
import importlib.machinery
import sys
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

KERNELS = Path("/opt/upstream/miner/pearl-gemm/src")
COMPILER = ("cutlass", "quack", "cuda", "triton")
# Llama 3.1 8B's matrices, and the most rows that each is multiplied by.
SHAPES = {(6144, 4096): 4096, (4096, 4096): 4096, (28672, 4096): 4096, (4096, 14336): 4096, (128256, 4096): 1024}
SIZES = (64, 128, 256, 384, 512, 768, 1024, 2048, 3072, 4096)
SHARED_MEMORY = {"sm_90": 232448, "sm_100": 232448, "sm_120": 101376}
WORDS = 8

pytestmark = pytest.mark.skipif(not KERNELS.exists(), reason="upstream's sources are only in the test image")


class Compiler(ModuleType):
    """Stands for a module of the compiler: a class for each capitalized name, and a function for each other."""

    __path__ = ()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in ("jit", "kernel"):
            found = lambda function=None, **_: function or (lambda f: f)  # noqa: E731
        elif name[0].isupper():
            found = type(name, (), {"width": 32, "__class_getitem__": classmethod(lambda cls, _: cls)})
        else:
            found = MagicMock(name=name)
        setattr(self, name, found)
        return found


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.partition(".")[0] in COMPILER:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return Compiler(spec.name)

    def exec_module(self, module):
        pass


@pytest.fixture
def kernels(monkeypatch):
    """Imports a module of upstream's kernels, as on a machine with a B300."""

    def forget():
        for name in [name for name in sys.modules if name.partition(".")[0] in (*COMPILER, "pearl_gemm")]:
            del sys.modules[name]

    import torch

    before = {n: m for n, m in sys.modules.items() if n.partition(".")[0] in (*COMPILER, "pearl_gemm")}
    forget()
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    monkeypatch.syspath_prepend(str(KERNELS))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))
    importlib.import_module("cutlass.utils").get_smem_capacity_in_bytes = SHARED_MEMORY.__getitem__
    yield lambda name: importlib.import_module(f"pearl_gemm.{name}")
    forget()
    sys.modules.update(before)


def b300_config(kernels, m, n, k):
    """The kernel's tuning for this shape on a B300, picked as the plugin picks it."""
    autotune, host = kernels("autotune"), kernels("mixed_gemm._host")
    arch = kernels("_utils._arch").Arch.SM100
    records, default = autotune.load_config("nvidia_b300"), host.default_mixed_gemm_config(arch)

    def config(tuning):
        return replace(default, **{**tuning, "ltile_rows": 4, "ltile_cols": 64})

    def legal(tuning):
        if tuning.get("ltile_cols", 64) != 64 or tuning.get("ltile_rows", 4) != 4:
            return False
        try:
            host.validate_mixed_gemm_config(m, n, k, config(tuning), arch=arch)
        except (TypeError, ValueError):
            return False
        return True

    shape = {"m": m, "n": n, "k": k}
    tuning = autotune.get_tuned("mixed_gemm", records, legal=legal, exact=True, **shape)
    tuning = tuning or autotune.route_small_m_mixed_gemm(m, n, k, ltile_rows=4, ltile_cols=64, arch=arch)
    if tuning is None:
        tuning = autotune.get_tuned("mixed_gemm", records, legal=legal, require_legal=True, **shape)
    host.validate_mixed_gemm_config(m, n, k, config(tuning), arch=arch)
    return config(tuning)


@pytest.mark.parametrize("n, k", SHAPES)
def test_a_b300_multiplies_every_batch_size_with_the_b200s_tuning(kernels, n, k):
    assert kernels("autotune").load_config("nvidia_b300") == kernels("autotune").load_config("nvidia_b200")
    for m in SIZES:
        if m <= SHAPES[n, k]:
            b300_config(kernels, m, n, k)


class Digests:
    """The buffer of hashes, which notes how often each word is written."""

    def __init__(self):
        self.words, self.writes = {}, Counter()

    def __setitem__(self, at, word):
        self.words[at] = word
        self.writes[at] += 1


@pytest.fixture
def hash_block(kernels, monkeypatch):
    """Runs the function that hashes a block's tiles for each of the block's threads, with the digests in a buffer."""
    kernel = kernels("mixed_gemm._kernel")
    plain = {"const_expr": lambda value: value, "Boolean": bool, "Uint32": int}
    for name, stand_in in plain.items():
        monkeypatch.setattr(kernel, name, stand_in)
    monkeypatch.setattr(kernel, "cutlass", SimpleNamespace(range_constexpr=range, min=min))
    # A tile's digest here is its 16 words of shared memory, cut to 8. The words name the tile.
    monkeypatch.setattr(kernel, "compress", lambda key, words, *_: words[:WORDS])

    def run(config, m, n, digests):
        cta_m = kernel.cta_tile_m(config.tile_m)
        columns = config.tile_n // config.ltile_cols
        messages = cta_m // config.ltile_rows * columns
        published = MagicMock()
        fused = SimpleNamespace(
            write_digests=digests is not None,
            msgs_cta=messages,
            hash_threads=-(-messages // 32) * 32,
            column_tiles=columns,
            cta_m=cta_m,
            ltile_rows=config.ltile_rows,
            ltile_cols=config.ltile_cols,
            problem_m=m,
            problem_n=n,
            _publish_hit=published,
            _digest_below_threshold=lambda digest, threshold: True,
        )

        class Word(int):
            def to(self, _):
                return self

        for block in product(range(-(-m // cta_m)), range(-(-n // config.tile_n))):

            class Staged:
                def __getitem__(self, at, block=block):
                    message, word = at
                    row, column = divmod(message, columns)
                    tile = block[0] * cta_m // 4 + row, block[1] * columns + column
                    return Word((tile[0] * (n // 64) + tile[1]) * 16 + word)

            for thread in range(128):
                args = Staged(), range(8), range(8), digests, *[None] * 6, 0, 1, block, thread
                kernel._FusedGemmSm100._compress_and_publish(fused, *args)
        return published

    return run


@pytest.mark.parametrize("m, n, k", [(64, 192, 4096), (384, 4096, 4096), (512, 6144, 4096), (512, 4096, 14336)])
def test_every_tiles_hash_is_written_once_in_its_place(kernels, hash_block, m, n, k):
    digests = Digests()
    published = hash_block(b300_config(kernels, m, n, k), m, n, digests)
    tiles = m // 4 * (n // 64)
    assert digests.words == {tile * WORDS + i: tile * 16 + i for tile in range(tiles) for i in range(WORDS)}
    assert set(digests.writes.values()) == {1}
    published.assert_not_called()


def test_a_batch_that_ends_inside_a_block_writes_nothing_past_the_end(kernels, hash_block):
    # Blocks of 128 rows and 128 columns, over 68 rows and 192 columns.
    config = kernels("mixed_gemm._host").MixedGemmConfig(tile_m=128, tile_n=128, cluster_m=1, ltile_cols=64)
    digests = Digests()
    hash_block(config, 68, 192, digests)
    assert sorted(digests.words) == list(range(68 // 4 * 3 * WORDS)) and set(digests.writes.values()) == {1}


def test_without_the_hashes_the_kernel_reports_wins_as_upstream_does(kernels, hash_block):
    published = hash_block(b300_config(kernels, 64, 192, 4096), 64, 192, None)
    assert published.call_count == 3 * 32  # Three blocks of 16 tiles, hashed by whole warps of 32 threads.


def test_the_host_builds_the_kernel_that_writes_hashes(kernels, monkeypatch):
    host, arch = kernels("mixed_gemm._host"), kernels("_utils._arch").Arch.SM100
    monkeypatch.setattr(host, "_FusedGemmSm100", lambda **_: SimpleNamespace(write_digests=False))
    config = host.MixedGemmConfig()
    assert host._fused_kernel(arch, config, snapshot_payload=False, write_digests=True).write_digests
    assert not host._fused_kernel(arch, config, snapshot_payload=False).write_digests
