"""SETUP, the protocol's Algorithm 2: the declared model's weight matrices, quantized as the GPU holds them.

A claim gives the Merkle roots of its whole weight matrix under a weights key,
so matching roots cover every code and scale of the matrix.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from pathlib import Path
from typing import Generic, TypeVar

import torch
from safetensors import safe_open

from ..upstream import LISTED_WEIGHTS_KEYS, QuantizedMatrix, WeightsKey, WeightTree
from . import block_fp8
from .router import Router

# Projections vLLM fuses into one tensor, with the parts' rows stacked in this order.
FUSED = {
    "self_attn.qkv_proj": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "mlp.gate_up_proj": ["mlp.gate_proj", "mlp.up_proj"],
}
# The part of a mixture-of-experts layer that the plugin adds noise to, and the matrix that it stacks its parts into.
EXPERT_PART = re.compile(r"^(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj)\.weight$")
STACKED_EXPERTS = "gate_up_proj"
# The matrix that chooses the experts of each row. The plugin adds no noise to it.
ROUTER = re.compile(r"^(model\.layers\.\d+\.mlp)\.gate\.weight$")
# Projections vLLM splits along their inputs across tensor-parallel GPUs. It splits the others along their outputs.
SPLIT_ALONG_INPUTS = ("self_attn.o_proj", "mlp.down_proj")
# Openings come for ten minutes after their commitment, and two more weights keys are issued meanwhile.
LIVE_WEIGHTS_KEYS = LISTED_WEIGHTS_KEYS + 3
BF16, FP8 = "BF16", "F8_E4M3"
# What a checkpoint in 8 bits calls the scales of a matrix, after the matrix's own name.
BLOCK_SCALES = "_scale_inv"
# Settings gives the number for the served model.
EXPERTS_PER_ROW = 8
T = TypeVar("T")


class BuiltOnce(Generic[T]):
    """Values built for a weights key: each once, however many threads ask, and the last used keys' kept."""

    def __init__(self, build: Callable[[WeightsKey, Hashable], T]):
        self._build = build
        self._values: dict[WeightsKey, dict[Hashable, Future[T]]] = {}
        self._lock = threading.Lock()

    def get(self, key: WeightsKey, name: Hashable) -> T:
        with self._lock:
            values = self._values[key] = self._values.pop(key, {})
            while len(self._values) > LIVE_WEIGHTS_KEYS:
                del self._values[next(iter(self._values))]
            value = values.get(name)
            first = value is None
            if first:
                value = values[name] = Future()
        if first:
            try:
                value.set_result(self._build(key, name))
            except BaseException as e:
                with self._lock:
                    values.pop(name)
                value.set_exception(e)
        return value.result()


class DeclaredWeights:
    """The weight matrices of the model's transformer layers, quantized as the plugin holds them.

    Each is stored as vLLM holds it: (output features, input features). With
    tensor parallelism, vLLM gives each GPU a shard of every matrix, and each
    shard is declared in place of the matrix.
    """

    LAYER = re.compile(r"^(model\.layers\.\d+)\.(.+)\.weight$")

    def __init__(self, matrices: dict[str, QuantizedMatrix], routers: dict[str, Router] | None = None):
        """Raises ValueError for experts without the router of their layer, by the layer's name in the checkpoint."""
        self.matrices = matrices
        self.routers = {name: self._router_of(name, m, routers or {}) for name, m in matrices.items() if m.experts}
        self._shapes = {m.shape for m in matrices.values()}
        # The names of the matrices of a shape, by their Merkle roots.
        self._names = BuiltOnce(self._names_by_roots)
        # A matrix's Merkle trees, built when first opened. They hold hashes only, a sixteenth of the matrix's bytes.
        self._trees = BuiltOnce(lambda key, name: WeightTree(self.matrices[name], key))

    @staticmethod
    def _router_of(name: str, matrix: QuantizedMatrix, routers: dict[str, Router]) -> Router:
        layer = name.split(".experts.")[0]
        if layer not in routers:
            raise ValueError(f"{layer} has experts, and the files hold no {layer}.gate.weight that chooses them")
        router = routers[layer]
        if len(router.weights) != matrix.experts:
            raise ValueError(f"the router of {layer} chooses among {len(router.weights)} experts, not {matrix.experts}")
        return router

    @classmethod
    def quantize(
        cls, tensors: dict[str, object], tensor_parallel: int = 1, experts_per_row: int = EXPERTS_PER_ROW
    ) -> DeclaredWeights:
        """Declares float matrices, as NumPy arrays or PyTorch tensors, by their names in a checkpoint."""
        routers = {m[1]: Router.declare(t, experts_per_row) for name, t in tensors.items() if (m := ROUTER.match(name))}
        matrices = {name: QuantizedMatrix.quantize(t) for name, t in tensors.items() if not ROUTER.match(name)}
        return cls(cls.split_like_vllm(matrices, tensor_parallel), routers)

    @classmethod
    def from_safetensors(
        cls,
        paths: list[Path],
        tensor_parallel: int = 1,
        power_of_two_scales: bool = False,
        experts_per_row: int = EXPERTS_PER_ROW,
    ) -> DeclaredWeights:
        """Declares a checkpoint's matrices. An fp8 matrix can be in another file than its scales.

        power_of_two_scales says that the server quantizes an fp8 checkpoint again, as DeepGEMM needs on a B200.
        """
        matrices, scales, routers = {}, {}, {}
        for path in paths:
            with safe_open(str(path), framework="pt") as f:
                scales |= {name: f.get_tensor(name) for name in f.keys() if name.endswith(f".weight{BLOCK_SCALES}")}
        for path in paths:
            with safe_open(str(path), framework="pt") as f:
                for name in f.keys():
                    if not cls.declares(name, f.get_slice(name)):
                        continue
                    tensor = f.get_tensor(name)
                    if router := ROUTER.match(name):
                        if tensor.dtype != torch.bfloat16:
                            raise ValueError(f"{name} chooses experts, and only a bf16 router can be declared")
                        routers[router[1]] = Router.declare(tensor, experts_per_row)
                        continue
                    if tensor.dtype == torch.float8_e4m3fn:
                        if name + BLOCK_SCALES not in scales:
                            raise ValueError(f"{name} is fp8, and the files hold no {name}{BLOCK_SCALES}")
                        tensor = block_fp8.decode(tensor, scales[name + BLOCK_SCALES], power_of_two_scales)
                    matrices[name] = QuantizedMatrix.quantize(tensor)
        return cls(cls.split_like_vllm(matrices, tensor_parallel), routers)

    @classmethod
    def split_like_vllm(cls, matrices: dict[str, QuantizedMatrix], tensor_parallel: int) -> dict[str, QuantizedMatrix]:
        """The matrices each of tensor_parallel GPUs holds: its shard of every part, fused as vLLM fuses them."""
        if tensor_parallel == 1:
            return cls.fuse_like_vllm(matrices)
        held = {}
        for gpu in range(tensor_parallel):
            shards = {
                name: m.shard(gpu, tensor_parallel, cls.LAYER.match(name).group(2) in SPLIT_ALONG_INPUTS)
                for name, m in matrices.items()
            }
            for name, shard in cls.fuse_like_vllm(shards).items():
                held[f"{name}, shard {gpu + 1} of {tensor_parallel}"] = shard
        return held

    @classmethod
    def declares(cls, name: str, tensor) -> bool:
        """Whether a checkpoint's tensor, as safetensors describes it, is a matrix of a transformer layer.

        Raises ValueError for one that is neither bf16 nor fp8. vLLM casts such
        a tensor to bf16 when it loads the model, and the plugin quantizes the
        result. The verifier quantizes the file's values, so its roots match
        the plugin's only if it repeats vLLM's cast exactly, which is untested.
        """
        if not cls.LAYER.match(name) or len(tensor.get_shape()) != 2:
            return False
        if tensor.get_dtype() not in (BF16, FP8):
            raise ValueError(f"{name} is {tensor.get_dtype()}, and only a bf16 or an fp8 checkpoint can be declared")
        return True

    @classmethod
    def fuse_like_vllm(cls, matrices: dict[str, QuantizedMatrix]) -> dict[str, QuantizedMatrix]:
        """Replace each complete group of parts with the fused matrix vLLM builds, in place."""
        layers = {m.group(1) for name in matrices if (m := cls.LAYER.match(name))}
        for layer in sorted(layers):
            for fused, parts in FUSED.items():
                names = [f"{layer}.{p}.weight" for p in parts]
                if all(n in matrices for n in names):
                    matrices[f"{layer}.{fused}.weight"] = QuantizedMatrix.stack([matrices.pop(n) for n in names])
        return cls.stack_experts(matrices)

    @staticmethod
    def stack_experts(matrices: dict[str, QuantizedMatrix]) -> dict[str, QuantizedMatrix]:
        """Replace the gate and up matrices of each layer's experts with the stack that the plugin multiplies by.

        Raises ValueError for a layer that lacks a part of an expert.
        """
        parts: dict[str, dict[tuple[int, str], str]] = {}
        for name in matrices:
            if part := EXPERT_PART.match(name):
                parts.setdefault(part[1], {})[int(part[2]), part[3]] = name
        for layer, names in parts.items():
            experts = range(len(names) // 2)
            if set(names) != {(expert, part) for expert in experts for part in ("gate_proj", "up_proj")}:
                raise ValueError(f"{layer} lacks a part of an expert")
            pairs = [tuple(matrices.pop(names[e, part]) for part in ("gate_proj", "up_proj")) for e in experts]
            matrices[f"{layer}.{STACKED_EXPERTS}.weight"] = QuantizedMatrix.stack_experts(pairs)
        return matrices

    def match(self, key: WeightsKey, shape: tuple[int, int], roots: tuple[bytes, bytes]) -> str | None:
        """The name of the declared matrix of this shape whose Merkle roots under key are roots, if any."""
        return self._names.get(key, shape).get(roots) if shape in self._shapes else None

    def tree(self, key: WeightsKey, name: str) -> WeightTree:
        """The Merkle trees of the declared matrix called name under key."""
        return self._trees.get(key, name)

    def _names_by_roots(self, key: WeightsKey, shape: tuple[int, int]) -> dict[tuple[bytes, bytes], str]:
        return {matrix.roots(key): name for name, matrix in self.matrices.items() if matrix.shape == shape}
