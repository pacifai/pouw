"""Compare every reported GPU digest with the Merkle opening and Pearl policy."""

import time
from collections import Counter

import numpy as np
import torch


def check_launch(total, hashes, keys):
    from blake3 import blake3

    batch, m, n = total.shape
    rows, cols = m // 4, n // 64
    if m % 4 or n % 64 or tuple(hashes.shape) != (batch, rows, cols, 32):
        raise ValueError("incomplete lottery grid")
    words = total.float().cpu().numpy().view(np.uint32)
    words = words.reshape(batch, rows, 4, cols, 64).transpose(0, 1, 3, 2, 4).reshape(batch, -1, 16, 16)
    lanes = np.zeros(words.shape[:-1], dtype=np.uint32)
    for i in range(16):
        lanes = lanes * np.uint32(0x9E3779B1) + words[..., i]
        lanes = (lanes << 13) | (lanes >> 19)
    expected = hashes.cpu().numpy().reshape(batch, -1, 32)
    for b, key in enumerate(keys.cpu().numpy()):
        for j, msg in enumerate(lanes[b]):
            if blake3(msg.astype("<u4").tobytes(), key=key.tobytes()).digest() != expected[b, j].tobytes():
                raise RuntimeError(f"GPU lottery fold/hash mismatch at sequence {b}, tile {j}")


def audit(pipe, p, total, hashes, queries, length):
    from miner_base.protocol import a_keys, noise_seed_b
    from pearl_mining import diagnose_jackpot_policy_v4

    from pouw.upstream import CommittedProduct, EncodedMatrix

    start = time.monotonic()
    batch = len(p.proofs)
    m, n = 4 * queries, length
    if total.shape != (batch, m, n) or tuple(p.a.shape) != (batch, m, 1024):
        raise ValueError("unexpected or missing QK result")
    check_launch(total, hashes, p.ready.keys)
    count = admitted = useful = valid = 0
    reasons = Counter()
    rejected = []
    cpu_hashes = hashes.cpu().numpy()
    gpu_keys = p.ready.keys.cpu().numpy()
    for index, (ac, asc, bc, bs) in enumerate(p.proofs):

        def checked_matrix(x, codes, scales):
            matrix = EncodedMatrix.encode(x.cpu().contiguous())
            cpu_codes, cpu_scales = matrix.planes()
            if not torch.equal(cpu_codes, codes.cpu()) or not torch.equal(cpu_scales, scales.cpu()):
                raise RuntimeError("GPU encoding differs from actual packed input")
            return matrix

        a = checked_matrix(p.a[index], ac, asc)
        b = checked_matrix(p.b[index], bc, bs)
        product = CommittedProduct(pipe.header, (pipe.key,), a, b)
        ka, kb = pipe.keys
        sb = noise_seed_b(product._b_tree.commitment.digest, kb, pipe.cfg.p_b(n))
        expected = a_keys(product._a_tree.commitment.digest, sb, ka, pipe.cfg.p_a(m)).jackpot_key
        if expected != gpu_keys[index].tobytes():
            raise RuntimeError(f"GPU commitment/key mismatch at sequence {index}")
        for i, j in product.tile_corners():
            proof = product.proof(i, j)
            digest, error = proof.tile_hash(pipe.header)
            if error:
                raise RuntimeError(error)
            real = max(0, min(64, length - queries + i // 4 + 1 - j)) * 4 * 1024
            useful += real
            count += 1
            if digest is None:
                text = diagnose_jackpot_policy_v4(pipe.header.upstream(), proof.plain)
                reasons[text.splitlines()[0]] += 1
                if len(rejected) < 8:
                    rejected.append({"sequence": index, "row": i, "column": j, "useful_macs": real, "policy": text})
                continue
            if digest != cpu_hashes[index, i // 4, j // 64].tobytes():
                raise RuntimeError(f"GPU digest differs from verifier at {(index, i, j)}")
            admitted += 1
            valid += real
    required = batch * 32 * 128 * (queries * (length - queries) + queries * (queries + 1) // 2)
    if required != useful or count != batch * queries * (length // 64):
        raise RuntimeError("missing QK work")
    quantum = getattr(pipe, "physical_row_quantum", 64)
    return {
        "useful_causal_qk_macs": useful,
        "eligible_causal_qk_macs": valid,
        "physical_row_quantum": quantum,
        "physical_tensor_core_macs": batch * ((m + quantum - 1) // quantum * quantum) * n * 1024,
        "unmasked_rectangle_macs": batch * m * n * 1024,
        "executed_qk_fraction": useful / required,
        "policy_eligible_qk_fraction": valid / required,
        "tiles_checked": count,
        "matched_admissible": admitted,
        "rejected": count - admitted,
        "rejection_reasons": dict(reasons),
        "first_rejections": rejected,
        "remote_accepted_macs": 0,
        "actual_pv_protected": False,
        "cpu_audit_seconds": time.monotonic() - start,
    }
