"""Fixed-slot graph replay for a sequential, uncached Llama prefill."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch

from .fold_ab import Fold, apply_maps
from .optimized import Variant
from .prep_ab import same


@dataclass(frozen=True)
class GraphVariant(Variant):
    fuse: bool = True
    batch_commit: bool = True
    batch_noise: bool = True
    direct_inputs: bool = False
    direct_output: bool = False
    fuse_projections: bool = False


ARMS = (
    GraphVariant("combined"),
    GraphVariant("inputs", direct_inputs=True),
    GraphVariant("output", direct_output=True),
    GraphVariant("direct", direct_inputs=True, direct_output=True),
    GraphVariant("projections", fuse_projections=True),
    GraphVariant("both", direct_inputs=True, direct_output=True, fuse_projections=True),
)


def project_value(x, weight, slot):
    b, t, h, d = slot.shape
    if x.shape != (b, t, weight.shape[1]) or weight.shape[0] != h * d:
        raise ValueError("unmatched V shape")
    if not slot.is_contiguous() or not x.is_contiguous() or slot.dtype != x.dtype:
        raise ValueError("incompatible V layout")
    torch.mm(x.view(b * t, -1), weight.t(), out=slot.view(b * t, h * d))
    return slot.view(b, t, h * d)


def require_slot(dst, src):
    # Singleton strides may differ without changing any address.
    if (
        dst.data_ptr() != src.data_ptr()
        or dst.dtype != src.dtype
        or dst.device != src.device
        or dst.shape != src.shape
        or any(n > 1 and a != b for n, a, b in zip(dst.shape, dst.stride(), src.stride(), strict=True))
    ):
        raise RuntimeError("attention did not receive its graph slot")


class DirectFold(Fold):
    """Q/K position maps and value projection write the next graph replay's operands."""

    def __init__(self, model, log):
        super().__init__(model, log)
        self.values = [layer.self_attn.v_proj for layer in model.model.layers]
        if any(
            type(v) is not torch.nn.Linear or v.bias is not None or v.weight.shape != (1024, 4096) for v in self.values
        ):
            raise ValueError("expected bias-free Llama value projections")
        self.target = None

    def bind(self, graph):
        if graph is not None and (torch.is_grad_enabled() or graph.owner != torch.cuda.current_stream()):
            raise RuntimeError("direct graph writes require the inference owner stream")
        self.target = graph
        self.written_v = self.written_qk = self.consumed = 0

    def value_writer(self, index, layer, original):
        def apply(x):
            if self.target is None:
                return original(x)
            if index != self.consumed or index != self.written_v:
                raise RuntimeError("unexpected value write")
            self.written_v += 1
            out = project_value(x, layer.weight, self.target.inputs[2])
            if self.check:
                same(out, original(x), "direct V")
            return out

        return apply

    def map_pair(self, q, k):
        if self.target is None:
            return super().map_pair(q, k)
        if self.written_qk != self.consumed or self.positions != self.consumed + 1:
            raise RuntimeError("unexpected Q/K write")
        self.written_qk += 1
        a, b, _ = self.target.inputs
        actual = apply_maps(q, self.table, slot=a), apply_maps(k, self.table, slot=b)
        if self.check:
            original = super().map_pair(q, k)
            same(actual[0], original[0], "direct Q")
            same(actual[1], original[1], "direct K")
        return actual

    def replay(self, index, graph, inputs):
        if (
            graph is not self.target
            or index != self.consumed
            or self.written_v != index + 1
            or self.written_qk != index + 1
            or graph.owner != torch.cuda.current_stream()
        ):
            raise RuntimeError("stale or misordered graph input")
        for dst, src in zip(graph.inputs, inputs, strict=True):
            require_slot(dst, src)
        graph.graph.replay()
        self.consumed += 1
        return graph.outputs

    def finish(self):
        super().finish()
        if self.target is not None and (self.consumed, self.written_v, self.written_qk) != (32, 32, 32):
            raise RuntimeError("missing direct writes or replays")
        self.target = None

    @contextmanager
    def install(self, llama):
        with ExitStack() as stack:
            stack.enter_context(super().install(llama))
            for index, layer in enumerate(self.values):
                stack.enter_context(patch.object(layer, "forward", self.value_writer(index, layer, layer.forward)))
            try:
                yield
            finally:
                self.target = None
