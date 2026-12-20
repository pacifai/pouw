"""Exhaustive local opening replay in a persistent pool of CPU-only workers."""

import atexit
import math
import multiprocessing
import os
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from pouw.verifier.packed_qk import CAUSAL_QK

from .audit import _checked_matrix, _omitted_mask, _validate

_POOL = None
_LOCK = threading.Lock()
# A 128-token sequence takes about 3 MiB. Retain the earliest entries so
# repeated prompts in larger batches can match the smaller batches.
_MAX_CACHE_ENTRIES = 1100
_MAX_ENTRY_BYTES = 4 * 1024**2
_UNDIAGNOSED = "policy rejection (additional diagnosis not collected)"


def _initialize_worker():
    for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def shutdown():
    """Drain the persistent pool; also called automatically on normal process exit."""
    global _POOL
    with _LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=True, cancel_futures=True)
            _POOL = None


atexit.register(shutdown)


def _pool():
    global _POOL
    workers = int(os.environ.get("PACKED_AUDIT_WORKERS", "8"))
    if not 8 <= workers <= 12:
        raise ValueError("PACKED_AUDIT_WORKERS must be in 8..12")
    with _LOCK:
        if _POOL is None:
            _POOL = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_worker,
            )
        elif _POOL._max_workers != workers:
            raise ValueError("worker count cannot change while the audit pool is alive")
        return _POOL, workers


def _ranges(tiles, workers, sequences):
    """Split each uncached sequence evenly, aiming for whole waves of workers."""
    chunks = min(tiles, workers // math.gcd(workers, sequences))
    return [(i * tiles // chunks, (i + 1) * tiles // chunks) for i in range(chunks)]


def _sequence_key(inputs, valid_length, quantum, tensors, *, causal_only=False):
    """Snapshot the exact bytes, never a digest alone or live CUDA graph storage."""
    import torch

    index, header, key, ac, asc, bc, bs, jackpot, hashes, queries, length = inputs
    arrays = (ac, asc, bc, bs, hashes)
    if sum(x.nbytes for x in (*arrays, *tensors)) > _MAX_ENTRY_BYTES:
        return None
    return (
        index,
        header,
        key,
        queries,
        length,
        valid_length,
        quantum,
        causal_only,
        jackpot,
        tuple((x.shape, x.dtype.str, x.tobytes()) for x in arrays),
        tuple(
            (tuple(x.shape), x.dtype, x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            for x in tensors
        ),
    )


def _replay(task, sample_diagnostics=False, *, causal_only=False, census=False):
    import numpy as np
    from miner_base.protocol import a_keys, commitment_keys, noise_seed_b
    from pearl_mining import diagnose_jackpot_policy_v4

    from pouw.upstream import CommittedProduct, EncodedMatrix
    from pouw.upstream.job_header import JobHeader, WeightsKey

    (
        index,
        header_bytes,
        key_bytes,
        ac,
        asc,
        bc,
        bs,
        expected_key,
        hashes,
        queries,
        length,
        begin,
        end,
        valid_length,
    ) = task
    if type(causal_only) is not bool:
        raise ValueError("causal_only must be bool")
    if causal_only:
        CAUSAL_QK.check_geometry(queries, length, valid_length)
        if type(begin) is not int or type(end) is not int or not 0 <= begin < end <= CAUSAL_QK.tiles:
            raise ValueError("invalid causal tile range")
        for data, shape, dtype in (
            (ac, (512, 1024), np.int8),
            (asc, (512, 128), np.uint16),
            (bc, (128, 1024), np.int8),
            (bs, (128, 128), np.uint16),
            (hashes, (128, 2, 32), np.uint8),
        ):
            if data.shape != shape or data.dtype != dtype:
                raise ValueError("invalid causal replay record")
        if hashes[_omitted_mask()].any():
            raise RuntimeError("nonzero omitted tile storage")
    header, key = JobHeader(header_bytes), WeightsKey(key_bytes)
    product = CommittedProduct(header, (key,), EncodedMatrix(ac, asc), EncodedMatrix(bc, bs))
    cfg = product._config
    ka, kb = commitment_keys(header_bytes, key_bytes)
    sb = noise_seed_b(product._b_tree.commitment.digest, kb, cfg.p_b(length))
    actual_key = a_keys(product._a_tree.commitment.digest, sb, ka, cfg.p_a(4 * queries)).jackpot_key
    if actual_key != expected_key:
        raise RuntimeError(f"GPU commitment/key mismatch at sequence {index}")
    count = admitted = useful = valid = 0
    reasons, rejected, failures, skipped = Counter(), [], Counter(), []
    mismatches = []
    columns = length // 64
    for tile in range(begin, end):
        if causal_only:
            i, j = CAUSAL_QK.corners[tile]
            row, column = i // 4, j // 64
        else:
            row, column = divmod(tile, columns)
            i, j = row * 4, column * 64
        proof = product.proof(i, j)
        digest, error = proof.tile_hash(header)
        if error:
            raise RuntimeError(error)
        real = max(0, min(64, valid_length - queries + row + 1 - j)) * 4 * 1024
        count += 1
        useful += real
        if digest is None:
            if causal_only and not census:
                raise RuntimeError(f"policy rejected required causal tile at {(index, i, j)}")
            # tile_hash already applied the full policy. Only limit the
            # additional diagnostic replay for this chunk's later rejections.
            if sample_diagnostics and rejected:
                reasons[_UNDIAGNOSED] += 1
                continue
            text = diagnose_jackpot_policy_v4(header.upstream(), proof.plain)
            reasons[text.splitlines()[0] if text else "empty policy diagnosis"] += 1
            for line in text.splitlines()[1:]:
                name, _, details = line.strip().partition(": ")
                if details.startswith("fail "):
                    failures[name] += 1
                if name == "unpredictable summands":
                    skipped.append(int(details.split("skippable=")[1].split()[0]))
            if len(rejected) < 8:
                rejected.append({"sequence": index, "row": i, "column": j, "useful_macs": real, "policy": text})
        else:
            if digest != hashes[row, column].tobytes():
                if causal_only:
                    raise RuntimeError(f"GPU digest differs from verifier at {(index, i, j)}")
                mismatches.append((index, i, j, real, bytes(digest)))
                continue
            admitted += 1
            valid += real
    return count, admitted, useful, valid, dict(reasons), rejected, failures, skipped, mismatches


class PolicyRejection(RuntimeError):
    def __init__(self, count, admitted, failure_counts, rejected):
        super().__init__(f"policy rejected {count - admitted} of {count} tiles")
        self.report = dict(tiles=count, admitted=admitted, failures=dict(failure_counts), examples=rejected[:1])


def audit(pipe, p, total, hashes, queries, length, *, valid_length=None, causal_only=False, census=False):
    start = time.monotonic()
    batch = len(p.proofs)
    valid_length = length if valid_length is None else valid_length
    accounting = _validate(pipe, p, total, hashes, queries, length, valid_length, causal_only=causal_only)
    quantum = accounting["physical_row_quantum"]
    cpu_hashes = hashes.cpu().numpy().copy()
    gpu_keys = p.ready.keys.cpu().numpy().copy()
    tiles = CAUSAL_QK.tiles if causal_only else queries * (length // 64)
    cache = getattr(pipe, "sequence_cache", None)

    pending, completed, new_keys = {}, {}, {}
    futures = []
    try:
        for index, (ac, asc, bc, bs) in enumerate(p.proofs):
            packed_a, a = _checked_matrix(p.a[index], ac, asc)
            packed_b, b = _checked_matrix(p.b[index], bc, bs)
            inputs = (
                index,
                bytes(pipe.header.raw),
                bytes(pipe.key.raw),
                a.codes,
                a.scales,
                b.codes,
                b.scales,
                gpu_keys[index].tobytes(),
                cpu_hashes[index],
                queries,
                length,
            )
            if cache is not None:
                tensors = (packed_a, packed_b, p.ready.x[index], p.ready.y[index], total[index])
                key = _sequence_key(inputs, valid_length, quantum, tensors, causal_only=causal_only)
                if key is not None:
                    if key in cache:
                        completed[index] = cache[key]
                        continue
                    if len(cache) + len(new_keys) < _MAX_CACHE_ENTRIES:
                        new_keys[index] = key
            pending[index] = inputs
        reused_tiles = len(completed) * tiles
        if pending:
            executor, workers = _pool()
            ranges = _ranges(tiles, workers, len(pending))
            for index, inputs in pending.items():
                for begin, end in ranges:
                    task = (*inputs, begin, end, valid_length)
                    extra = {"census": True} if census else {}
                    future = executor.submit(_replay, task, cache is not None, causal_only=causal_only, **extra)
                    futures.append((index, future))
                completed[index] = []
            for index, future in futures:
                completed[index].append(future.result())

        count = admitted = useful = valid = 0
        reasons, rejected, failures, skipped = Counter(), [], Counter(), []
        mismatches = []
        for index in range(batch):
            if sum(result[0] for result in completed[index]) != tiles:
                raise RuntimeError(f"incomplete tile replay at sequence {index}")
            for c, a, u, v, why, first, failed, skipped_counts, errors in completed[index]:
                if errors and not getattr(pipe, "diagnose_mismatch", False):
                    raise RuntimeError(f"GPU digest differs from verifier at {errors[0][:3]}")
                mismatches.extend(errors)
                count += c
                admitted += a
                useful += u
                valid += v
                reasons.update(why)
                failures.update(failed)
                skipped.extend(skipped_counts)
                rejected.extend(item.copy() for item in first[: max(0, 8 - len(rejected))])
        if (
            census
            and reasons
            and not mismatches
            and count == batch * tiles
            and count == admitted + sum(reasons.values())
        ):
            raise PolicyRejection(count, admitted, failures, rejected)
        if causal_only and (count != admitted or valid != useful or mismatches or reasons):
            raise RuntimeError("incomplete causal replay")
    except PolicyRejection:
        # Every future has finished. Keep the pool for the next independent product.
        raise
    except BaseException:
        for _, future in futures:
            future.cancel()
        # Never leave a failed audit's work racing the next timed benchmark.
        shutdown()
        raise
    required = accounting["useful_causal_qk_macs"]
    if required != useful or count != batch * tiles or sum(reasons.values()) + len(mismatches) != count - admitted:
        raise RuntimeError("missing QK work or rejection diagnoses")
    details = []
    if mismatches:
        from .reconcile import compare_tile

        for item in mismatches[:3]:
            details.append(compare_tile(pipe, p, total, *item))
        print(f"ERROR: {len(mismatches)} unmatched GPU digests, counted as zero work", flush=True)
    lost = sum(e[3] for e in mismatches)
    # Publish only after all sequences, their diagnostics and totals pass.
    for index, key in new_keys.items():
        cache[key] = tuple(completed[index])
    return {
        **accounting,
        "eligible_causal_qk_macs": valid + lost,
        "matched_causal_qk_macs": valid,
        "executed_qk_fraction": useful / required,
        "policy_eligible_qk_fraction": (valid + lost) / required,
        "matched_qk_fraction": valid / required,
        "mismatched_macs": lost,
        "mismatched_tiles": len(mismatches),
        "mismatch_details": details,
        "tiles_checked": count,
        "reused_tiles": reused_tiles,
        "matched_admissible": admitted,
        "rejected": count - admitted - len(mismatches),
        "rejection_reasons": dict(reasons),
        "rejections_without_diagnosis": reasons[_UNDIAGNOSED],
        "all_failed_checks": dict(failures),
        "rejected_skippable_range": [min(skipped), max(skipped)] if skipped else None,
        "first_rejections": rejected,
        "remote_accepted_macs": 0,
        "actual_pv_protected": False,
        "cpu_audit_seconds": time.monotonic() - start,
    }
