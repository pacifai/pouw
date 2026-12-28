"""The declared model's weights, and the check that a proof used one of them.

A proof commits to its whole weight matrix through two Merkle roots keyed by
a weights key, one over the matrix's 8-bit codes and one over its bf16 scales,
so matching roots cover every code and scale of the matrix.
"""

from __future__ import annotations

import re
import threading
from concurrent.futures import Future
from pathlib import Path

from safetensors import safe_open

from ..upstream import LISTED_WEIGHTS_KEYS, QuantizedMatrix, WeightsKey, WeightTree

# Projections vLLM fuses into one tensor, with the parts' rows stacked in this order.
FUSED = {
    "self_attn.qkv_proj": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "mlp.gate_up_proj": ["mlp.gate_proj", "mlp.up_proj"],
}
# Projections vLLM splits along their inputs across tensor-parallel GPUs. It splits the others along their outputs.
SPLIT_ALONG_INPUTS = ("self_attn.o_proj", "mlp.down_proj")
# Weights keys whose Merkle roots stay cached, each with one entry per declared matrix shape.
CACHED_WEIGHTS_KEYS = 16
BF16 = "BF16"


class DeclaredWeights:
    """The weight matrices of the model's transformer layers, encoded as the plugin commits them.

    Each is stored as vLLM holds it: (output features, input features). With
    tensor parallelism, vLLM gives each GPU a shard of every matrix, and each
    shard is declared in place of the matrix.
    """

    LAYER = re.compile(r"^(model\.layers\.\d+)\.(.+)\.weight$")

    def __init__(self, matrices: dict[str, QuantizedMatrix]):
        self.matrices = matrices
        self._shapes = {m.shape for m in matrices.values()}
        self._roots: dict[tuple[WeightsKey, int, int], Future[dict[tuple[bytes, bytes], str]]] = {}
        # Each matrix's Merkle trees under the newest weights keys, built when first opened. A tree
        # holds hashes only, one sixteenth of its matrix's bytes.
        self._trees: dict[WeightsKey, dict[str, Future[WeightTree]]] = {}
        self._lock = threading.Lock()

    @classmethod
    def encode(cls, tensors: dict[str, object], tensor_parallel: int = 1) -> DeclaredWeights:
        """Declares float matrices, as NumPy arrays or PyTorch tensors, by their names in a checkpoint."""
        return cls(
            cls.split_like_vllm({name: QuantizedMatrix.encode(t) for name, t in tensors.items()}, tensor_parallel)
        )

    @classmethod
    def from_safetensors(cls, paths: list[Path], tensor_parallel: int = 1) -> DeclaredWeights:
        matrices = {}
        for path in paths:
            with safe_open(str(path), framework="pt") as f:
                for name in f.keys():
                    if cls.declares(name, f.get_slice(name)):
                        matrices[name] = QuantizedMatrix.encode(f.get_tensor(name))
        return cls(cls.split_like_vllm(matrices, tensor_parallel))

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

        Raises ValueError for one that isn't bf16. vLLM casts such a tensor to
        bf16 when it loads the model, and the plugin encodes the result. The
        verifier encodes the file's values, so its roots match the plugin's
        only if it repeats vLLM's cast exactly, which is untested.
        """
        if not cls.LAYER.match(name) or len(tensor.get_shape()) != 2:
            return False
        if tensor.get_dtype() != BF16:
            raise ValueError(f"{name} is {tensor.get_dtype()}, and only a bf16 checkpoint can be declared")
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
        return matrices

    def has_shape(self, n: int, k: int) -> bool:
        return (n, k) in self._shapes

    def match(self, key: WeightsKey, n: int, k: int, roots: tuple[bytes, bytes]) -> str | None:
        """Name of the declared (n, k) matrix whose roots under key are roots, if any."""
        cache_key = (key, n, k)
        with self._lock:
            names = self._roots.get(cache_key)
            first = names is None
            if first:
                names = self._roots[cache_key] = Future()
                self._forget_old_keys()
        if first:
            try:
                names.set_result({m.roots(key): name for name, m in self.matrices.items() if m.shape == (n, k)})
            except BaseException as e:
                with self._lock:
                    if self._roots.get(cache_key) is names:
                        del self._roots[cache_key]
                names.set_exception(e)
                raise
        return names.result().get(roots)

    def tree(self, key: WeightsKey, name: str) -> WeightTree:
        """The Merkle trees of the declared matrix called name under key, kept for the keys that live jobs list."""
        with self._lock:
            trees = self._trees.setdefault(key, {})
            # Jobs issued before and after a new key list one key more between them than either does.
            while len(self._trees) > LISTED_WEIGHTS_KEYS + 1:
                del self._trees[next(iter(self._trees))]
            tree = trees.get(name)
            first = tree is None
            if first:
                tree = trees[name] = Future()
        if first:
            try:
                tree.set_result(WeightTree(self.matrices[name], key))
            except BaseException as e:
                with self._lock:
                    if trees.get(name) is tree:
                        del trees[name]
                tree.set_exception(e)
                raise
        return tree.result()

    def _forget_old_keys(self) -> None:
        while len(self._roots) > CACHED_WEIGHTS_KEYS * len(self._shapes):
            del self._roots[next(iter(self._roots))]
