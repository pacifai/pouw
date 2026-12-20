"""Adapt pinned Pearl SM90 GEMM to record every digest under its request's key."""

import hashlib
import importlib.util
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from .request_cuda import replace_once

PINS = {
    "_kernel_register_acc": "ca8b8ef9a5fb8872f5a876ac3ed4f4291fe12dd7d160a8c85677d9e9f5083842",
    "_kernel_sm90": "4bd221d25c80c89c34f55bcc9414bd4ef2b2a9f4c0635c8b624545f414f731fb",
}


def adapt(root):
    """Create a separate CuTe kernel without editing the upstream package."""
    sources = {}
    for name, digest in PINS.items():
        raw = (root / (name + ".py")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError("unexpected Pearl implementation " + name)
        sources[name] = raw.decode()
    common, sm = sources.values()
    # Each compression warp stores all eight digest words for every logical tile.
    common = replace_once(common, "chaining_value = [mKey[i] for i in range(8)]", "chaining_value = mKey")
    common = replace_once(
        common,
        "list(chaining_value),",
        "[chaining_value[(tile_row // self.group_tiles) * 8 + i] for i in range(8)],",
    )
    start = common.index("            local_hit = self._digest_below_threshold")
    stop = common.index("        cute.arch.barrier_arrive(", start)
    common = (
        common[:start]
        + """            if in_bounds & is_message:
                offset = (tile_row * (self.problem_n // self.ltile_cols) + tile_column) * 8
                for i in cutlass.range_constexpr(8):
                    mRecord[offset + i] = digest[i]
"""
        + common[stop:]
    )
    # Stage the same FP32 reciprocal the reference computes, including its rounding.
    common = replace_once(common, "self.tile_m * 2 + self.tile_n * 4", "self.tile_m * 4 + self.tile_n * 4")
    common = replace_once(common, "MemRange[cutlass.BFloat16, self.tile_m]", "MemRange[Float32, self.tile_m]")
    sm = replace_once(sm, "from ._kernel_register_acc import (", "from ._pouw_acc import (")
    sm = replace_once(sm, "cute.arch.rcp_approx(sAlA[row].to(Float32))", "sAlA[row]")
    # Keep the BF16 correction's own FP32 accumulator. Adding each partial
    # correction into the raw FP8 result would change numerical semantics.
    sm = replace_once(sm, "zero_init=Boolean(False)", "zero_init=Boolean(True)")
    sm = replace_once(
        sm,
        "self._issue_peel(ab_pipeline, ab_read_state, tiled_mma_peel, acc, tCrPa, tCrPb)",
        "correction = cute.make_fragment_like(acc)\n"
        "            self._issue_peel(ab_pipeline, ab_read_state, tiled_mma_peel, correction, tCrPa, tCrPb)",
    )
    sm = replace_once(
        sm,
        "            self._store_epilogue(",
        """            acc.store(acc.load() + correction.load())
            self._store_epilogue(""",
    )
    return {"_pouw_acc": common, "_pouw_sm90": sm}


@lru_cache(maxsize=1)
def kernel_class():
    from pearl_gemm.mixed_gemm import _kernel_sm90

    sources = adapt(Path(_kernel_sm90.__file__).parent)
    # CuTe reads each decorated function's source while tracing.
    tmp = tempfile.TemporaryDirectory(prefix="request_gemm_")
    for name, body in sources.items():
        path = Path(tmp.name) / (name + ".py")
        path.write_text(body)
        module_name = _kernel_sm90.__package__ + "." + name
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module._FusedGemmSm90, tmp


def shape(m, n, k):
    if m not in (64, 128, 2048, 8192, 8320) or n <= 0 or n % 128 or k not in (4096, 14336):
        raise ValueError(f"unsupported dense shape {m, n, k}")
    return min(m, 128), 128


class DenseGemm:
    def __init__(self):
        self.cache = {}

    def __call__(self, ax, by, left, right, alpha, inverse, keys):
        from pearl_gemm.mixed_gemm import _host as host

        m, k = ax.shape
        n = by.size(0)
        tm, tn = shape(m, n, k)
        dev = ax.device
        if not ax.is_cuda or torch.cuda.get_device_capability(dev) != (9, 0):
            raise ValueError("Hopper required")
        fp8, bf = torch.float8_e4m3fn, torch.bfloat16
        for x, size, dtype in (
            (ax, (m, k), fp8),
            (by, (n, k), fp8),
            (left, (m, 64), bf),
            (right, (n, 64), bf),
            (alpha, (m,), bf),
            (inverse, (n,), torch.float32),
            (keys, (m // (4 if m <= 128 else 128), 32), torch.uint8),
        ):
            if x.shape != size or x.dtype != dtype or x.device != dev or not x.is_contiguous() or x.data_ptr() % 16:
                raise ValueError(f"bad SM90 operand {x.shape} {x.dtype}, expected {size} {dtype}")
        inv_a = alpha.float().reciprocal()
        # Single-token products average four FP32 rows before BF16 conversion.
        out = torch.empty((m, n), dtype=torch.float32 if m <= 128 else bf, device=dev)
        hashes = torch.empty((m // 4, n // 64, 32), device=dev, dtype=torch.uint8)
        key_words = keys.view(torch.uint32).view(-1)
        # The threshold, lock and B-stamp slots are unused by all-digest capture.
        dummy = key_words[:8]
        tensors = (
            ax,
            by,
            left,
            right,
            inv_a,
            inverse,
            key_words,
            dummy,
            out,
            hashes.view(torch.uint32).view(-1),
            dummy.view(torch.int32),
            dummy,
            None,
            None,
            None,
            None,
        )
        args = tuple(host.from_dlpack(x, assumed_align=16) if x is not None else None for x in tensors)
        stream = host.get_stream(dev.index or 0)
        key = (dev, m, n, k)
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up all SM90 shapes before capture")
            klass, _ = kernel_class()
            clusters = host.Int32(host.get_max_active_clusters(1))
            kernel = klass(tile_m=tm, tile_n=tn, cluster_m=1, cluster_n=1, ltile_rows=4, ltile_cols=64)
            kernel.group_tiles = 1 if m <= 128 else 32
            compiled = host.cute.compile(kernel, *args, host.Int32(0), host.Int32(0), clusters, stream)
            self.cache[key] = compiled, clusters
        compiled, clusters = self.cache[key]
        compiled(*args, host.Int32(0), host.Int32(0), clusters, stream)
        return out, hashes
