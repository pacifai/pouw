"""One job's 32-layer, batch-16 causal QK prefill and commitment."""

import torch

from pouw.prover.packed_qk import PackedQKCommitter
from pouw.upstream import CommittedProduct, EncodedMatrix, JobMessage
from pouw.verifier.packed_qk import CAUSAL_QK

from .device_prep import Replay
from .factorial import FactorialPrep, FactorialVariant
from .incremental import fused_product

BATCH = 16
LAYERS = 32
PREFILL = FactorialVariant("overlap_center_causal", overlap=True, center=True, causal=True)


def snapshot(job, planes, hashes):
    """Take ownership before the next layer reuses the graph's buffers."""
    batch = len(planes)
    if not batch or hashes.shape != (batch, 128, 2, 32) or hashes.dtype != torch.uint8:
        raise ValueError("expected one rectangular hash buffer per product")
    specs = ((512, 1024, torch.int8), (512, 128, torch.bfloat16), (128, 1024, torch.int8), (128, 128, torch.bfloat16))
    copies = []
    for tensors, (rows, width, dtype) in zip(zip(*planes, strict=True), specs, strict=True):
        if any(t.shape != (rows, width) or t.dtype != dtype for t in tensors):
            raise ValueError("incorrect packed QK plane")
        owned = torch.stack(tensors).cpu()
        copies.append((owned.view(torch.uint16) if dtype == torch.bfloat16 else owned).numpy())
    keys = job.listed_weights_keys()
    slots = tuple(t.numpy().tobytes() for t in hashes.cpu())
    products = []
    for (ac, asc, bc, bs), buf in zip(zip(*copies, strict=True), slots, strict=True):
        CAUSAL_QK.compact(buf)
        products.append(CommittedProduct(job.header, keys, EncodedMatrix(ac, asc), EncodedMatrix(bc, bs)))
    return products, slots


class CausalPrefill:
    """Run folded, position-transformed Q/K and unexpanded V in token-major order."""

    def __init__(self, job: JobMessage):
        self.job = job
        self.graph = None
        self.products = []
        self.slots = []

    @torch.no_grad()
    def __call__(self, layer, q, k, v):
        if type(layer) is not int or not 0 <= layer < LAYERS or layer * BATCH != len(self.products):
            raise ValueError("expected each layer once in order")
        if q.shape != (BATCH, 128, 32, 128) or k.shape != (BATCH, 128, 8, 128) or v.shape != k.shape:
            raise ValueError("expected 16 unpadded 128-token sequences")
        if self.graph is None:
            keys = self.job.listed_weights_keys()
            # The captured kernels reference job keys and configuration buffers.
            self.pipe = FactorialPrep(q.device, (keys[0], self.job.header), BATCH, PREFILL)
            pipe = self.pipe
            self.graph = Replay(
                pipe,
                (q, k, v),
                True,
                execute_fn=lambda x, y, z: fused_product(
                    pipe, x, y, z, token_major=True, fuse_projections=True, correction_stream=pipe.correction_stream
                ),
            )
        ((prepared, _, _, hashes),), attention = self.graph(q, k, v)
        self.capture(layer, prepared.proofs, hashes)
        # Consume the borrowed attention view before the next call.
        return attention.transpose(1, 2)

    def capture(self, layer, planes, hashes):
        """Also accept the same outputs from the direct-buffer graph."""
        if type(layer) is not int or not 0 <= layer < LAYERS or layer * BATCH != len(self.products):
            raise ValueError("expected each layer once in order")
        products, slots = snapshot(self.job, planes, hashes)
        if len(products) != BATCH:
            raise RuntimeError("missing packed products")
        self.products.extend(products)
        self.slots.extend(slots)

    def committer(self):
        if len(self.products) != BATCH * LAYERS:
            raise RuntimeError("incomplete causal prefill")
        return PackedQKCommitter(self.job, self.products, self.slots)
