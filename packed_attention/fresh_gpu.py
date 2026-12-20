"""Replay captured encoded operands under a fresh job on Hopper.

Both arms use the same digest kernel here. These hashes belong to the
new statement, independent of the original serving launch.
"""

import torch
from miner_base.protocol import a_keys, commitment_keys, noise_line_key, noise_seed_b
from vllm_miner import b_prepare_cpu as bp

from pouw.upstream import CommittedProduct, EncodedMatrix
from pouw.verifier.jobs import Job

from .request_cuda import extension


def _keys(job, a, b):
    product = CommittedProduct(job.header, job.weights_keys, a, b)
    ka, kb = commitment_keys(job.header.raw, product.weights_key.raw)
    cfg = product._config
    seed = noise_seed_b(product._b_tree.commitment.digest, kb, cfg.p_b(b.shape[0]))
    keys = a_keys(product._a_tree.commitment.digest, seed, ka, cfg.p_a(a.shape[0]))
    return keys.noise_line_key, noise_line_key(seed), keys.jackpot_key


def _noised(ext, operand, key, basis, side):
    rows, k = operand.shape
    codes, scales = operand.planes()
    if codes.dtype != torch.int8 or scales.dtype != torch.bfloat16 or scales.shape != (rows, k // 8):
        raise ValueError("invalid activation or weight planes")
    # The decode kernel accepts sixteen independent four-row groups at once.
    # Only the first group enters the commitment. Its row counters start at zero.
    groups = 16 if rows == 4 else 1
    key_bytes = torch.tensor(list(key), dtype=torch.uint8, device="cuda").repeat(groups, 1)

    def stack(plane):
        return plane.cuda().expand(groups, -1, -1).contiguous()

    values, _, _ = ext.noise(stack(codes), stack(scales), key_bytes, basis, side)
    values = values.flatten(0, 1)
    if groups > 1:
        values[rows:].zero_()
    return values


@torch.no_grad()
def digests(job: Job, a: EncodedMatrix, b: EncodedMatrix) -> bytes:
    """Return raw tile hashes in [m/4, n/64, 32] order, without a policy or target filter."""
    m, k = a.shape
    n, width = b.shape
    if m not in (4, 128) or k != width or k not in (4096, 14336) or n not in (4096, 6144, 14336, 28672):
        raise ValueError(f"unexpected replay geometry {a.shape}, {b.shape}")
    if torch.cuda.get_device_capability() != (9, 0):
        raise ValueError("Hopper required")
    ext = extension()
    na, nb, ticket = _keys(job, a, b)
    f1, f2 = (bp._lines(nb, label, k).view(torch.uint8).cuda()[None] for label in (bp.LABEL_F1, bp.LABEL_F2))
    x = _noised(ext, a, na, f1, 0)
    y = _noised(ext, b, nb, f2, 1)
    # Split after noising so the second half of a prompt keeps its original row offsets.
    owners = torch.tensor(list(ticket), dtype=torch.uint8, device="cuda").repeat(16, 1)
    grid = torch.cat([ext.dense(chunk, y, owners)[1] for chunk in x.split(64)])[: m // 4]
    if grid.shape != (m // 4, n // 64, 32) or grid.dtype != torch.uint8:
        raise RuntimeError("unexpected digest grid")
    return grid.cpu().numpy().tobytes()


def gpu(job: Job, label: str, a: EncodedMatrix, b: EncodedMatrix) -> bytes:
    """Callback for the paired credit trial. The projection label is for reporting only."""
    return digests(job, a, b)
