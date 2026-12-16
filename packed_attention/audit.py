"""Compare every reported GPU digest with the Merkle opening and Pearl policy."""

import time
from collections import Counter

import numpy as np
import torch

from pouw.verifier.packed_qk import CAUSAL_QK


def _omitted_mask():
    # The kernel's rectangular output storage is reused across graph replays.
    omitted = np.ones((128, 2), dtype=bool)
    for i, j in CAUSAL_QK.corners:
        omitted[i // 4, j // 64] = False
    return omitted


def check_launch(total, hashes, keys, *, causal_only=False):
    from blake3 import blake3

    if type(causal_only) is not bool:
        raise ValueError("causal_only must be bool")
    batch, m, n = total.shape
    rows, cols = m // 4, n // 64
    if not batch or m % 4 or n % 64 or tuple(hashes.shape) != (batch, rows, cols, 32):
        raise ValueError("incomplete lottery grid")
    if keys.shape != (batch, 32) or keys.dtype != torch.uint8 or hashes.dtype != torch.uint8:
        raise ValueError("unexpected lottery keys or hash type")
    words = total.float().cpu().numpy().view(np.uint32)
    words = words.reshape(batch, rows, 4, cols, 64).transpose(0, 1, 3, 2, 4).reshape(batch, -1, 16, 16)
    expected = hashes.cpu().numpy().reshape(batch, -1, 32)
    if causal_only:
        CAUSAL_QK.check_geometry(rows, n, n)
        if total.dtype != torch.float32:
            raise ValueError("expected FP32 tile totals")
        omitted = _omitted_mask().ravel()
        if words[:, omitted].any() or expected[:, omitted].any():
            raise RuntimeError("nonzero omitted tile storage")
        words, expected = words[:, ~omitted], expected[:, ~omitted]
    lanes = np.zeros(words.shape[:-1], dtype=np.uint32)
    for i in range(16):
        lanes = lanes * np.uint32(0x9E3779B1) + words[..., i]
        lanes = (lanes << 13) | (lanes >> 19)
    for b, key in enumerate(keys.cpu().numpy()):
        for j, msg in enumerate(lanes[b]):
            if blake3(msg.astype("<u4").tobytes(), key=key.tobytes()).digest() != expected[b, j].tobytes():
                raise RuntimeError(f"GPU lottery fold/hash mismatch at sequence {b}, tile {j}")


def _accounting(batch, queries, length, valid_length, quantum, *, causal_only):
    if type(causal_only) is not bool or type(quantum) is not int or quantum <= 0:
        raise ValueError("invalid QK execution mode or row quantum")
    if not batch or not 0 < queries <= length or length % 64:
        raise ValueError("invalid QK audit geometry")
    if not queries <= valid_length <= length or (queries != 1 and valid_length != length):
        raise ValueError("padding only supported for single-token decode")
    m = 4 * queries
    rectangle = m * length * 1024
    physical = (m + quantum - 1) // quantum * quantum * length * 1024
    useful = 4096 * (queries * (valid_length - queries) + queries * (queries + 1) // 2)
    omitted = 0
    if causal_only:
        CAUSAL_QK.check_geometry(queries, length, valid_length)
        if quantum != 64 or rectangle != CAUSAL_QK.rectangle or useful != CAUSAL_QK.useful:
            raise ValueError("unexpected packed causal execution geometry")
        physical = CAUSAL_QK.work
        omitted = CAUSAL_QK.omitted_tiles
    valid_rectangle = m * valid_length * 1024
    omitted_macs = rectangle - physical if causal_only else 0
    return {
        "causal_only": causal_only,
        "useful_causal_qk_macs": batch * useful,
        "physical_row_quantum": quantum,
        "physical_tensor_core_macs": batch * physical,
        "unmasked_rectangle_macs": batch * rectangle,
        "rectangular_tiles": batch * queries * (length // 64),
        "omitted_tiles": batch * omitted,
        "omitted_macs": batch * omitted_macs,
        "causal_overcompute_macs": batch * (valid_rectangle - omitted_macs - useful),
        "padding_macs": batch * (physical - valid_rectangle + omitted_macs),
    }


def _checked_matrix(x, codes, scales):
    from pouw.upstream import EncodedMatrix

    packed = x.cpu().contiguous()
    matrix = EncodedMatrix.encode(packed)
    for expected, actual in zip(matrix.planes(), (codes, scales), strict=True):
        if (
            expected.shape != actual.shape
            or expected.dtype != actual.dtype
            or not torch.equal(expected.contiguous().view(torch.uint8), actual.cpu().contiguous().view(torch.uint8))
        ):
            raise RuntimeError("GPU encoding differs from actual packed input")
    return packed, matrix


def _validate(pipe, p, total, hashes, queries, length, valid_length, *, causal_only):
    batch = len(p.proofs)
    accounting = _accounting(
        batch, queries, length, valid_length, getattr(pipe, "physical_row_quantum", 64), causal_only=causal_only
    )
    if total.shape != (batch, 4 * queries, length) or p.a is None or p.a.shape != (batch, 4 * queries, 1024):
        raise ValueError("unexpected or missing QK result")
    if p.b is None or p.b.shape != (batch, length, 1024):
        raise ValueError("unexpected or missing QK operands")
    check_launch(total, hashes, p.ready.keys, causal_only=causal_only)
    return accounting


def audit(pipe, p, total, hashes, queries, length, *, causal_only=False):
    from miner_base.protocol import a_keys, noise_seed_b
    from pearl_mining import diagnose_jackpot_policy_v4

    from pouw.upstream import CommittedProduct

    start = time.monotonic()
    m, n = 4 * queries, length
    accounting = _validate(pipe, p, total, hashes, queries, length, length, causal_only=causal_only)
    count = admitted = useful = valid = 0
    reasons = Counter()
    rejected = []
    cpu_hashes = hashes.cpu().numpy()
    gpu_keys = p.ready.keys.cpu().numpy()
    for index, (ac, asc, bc, bs) in enumerate(p.proofs):
        _, a = _checked_matrix(p.a[index], ac, asc)
        _, b = _checked_matrix(p.b[index], bc, bs)
        product = CommittedProduct(pipe.header, (pipe.key,), a, b)
        ka, kb = pipe.keys
        sb = noise_seed_b(product._b_tree.commitment.digest, kb, pipe.cfg.p_b(n))
        expected = a_keys(product._a_tree.commitment.digest, sb, ka, pipe.cfg.p_a(m)).jackpot_key
        if expected != gpu_keys[index].tobytes():
            raise RuntimeError(f"GPU commitment/key mismatch at sequence {index}")
        corners = CAUSAL_QK.corners if causal_only else product.tile_corners()
        for i, j in corners:
            proof = product.proof(i, j)
            digest, error = proof.tile_hash(pipe.header)
            if error:
                raise RuntimeError(error)
            real = max(0, min(64, length - queries + i // 4 + 1 - j)) * 4 * 1024
            useful += real
            count += 1
            if digest is None:
                if causal_only:
                    raise RuntimeError(f"policy rejected required causal tile at {(index, i, j)}")
                text = diagnose_jackpot_policy_v4(pipe.header.upstream(), proof.plain)
                reasons[text.splitlines()[0]] += 1
                if len(rejected) < 8:
                    rejected.append({"sequence": index, "row": i, "column": j, "useful_macs": real, "policy": text})
                continue
            if digest != cpu_hashes[index, i // 4, j // 64].tobytes():
                raise RuntimeError(f"GPU digest differs from verifier at {(index, i, j)}")
            admitted += 1
            valid += real
    required = accounting["useful_causal_qk_macs"]
    if required != useful or count != accounting["rectangular_tiles"] - accounting["omitted_tiles"]:
        raise RuntimeError("missing QK work")
    return {
        **accounting,
        "eligible_causal_qk_macs": valid,
        "matched_causal_qk_macs": valid,
        "executed_qk_fraction": useful / required,
        "policy_eligible_qk_fraction": valid / required,
        "matched_qk_fraction": valid / required,
        "mismatched_tiles": 0,
        "tiles_checked": count,
        "matched_admissible": admitted,
        "rejected": count - admitted,
        "rejection_reasons": dict(reasons),
        "first_rejections": rejected,
        "remote_accepted_macs": 0,
        "actual_pv_protected": False,
        "cpu_audit_seconds": time.monotonic() - start,
    }
