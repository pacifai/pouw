"""Actual in-process verification of fresh complete jobs on captured products."""

import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pouw.hash_tree import HashTree
from pouw.setup.declared_weights import DeclaredWeights
from pouw.setup.protocol_settings import ProtocolSettings
from pouw.upstream import CommittedProduct, EncodedMatrix
from pouw.verifier.commitments import NO_HASH, Commitment, CommittedTilesVerifier, ProductClaim
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.summary import CommittedWork

_SETTINGS = ProtocolSettings(committed_tiles=True)
_STATE = None


def _verifier(weights):
    s = _SETTINGS
    issuer = JobIssuer(s.target(), s.job_interval_s, s.max_job_age_s, s.weights_key_interval_s)
    return CommittedTilesVerifier(issuer, weights, picks=s.picks_per_commitment)


def _cpu_count():
    count = len(os.sched_getaffinity(0))
    try:
        quota, period = map(int, Path("/sys/fs/cgroup/cpu.max").read_text().split())
        count = min(count, quota // period)
    except (OSError, ValueError):
        pass
    return max(1, min(22, count - 1))


def _initialize(opened, lock, name, paths, now):
    global _STATE
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    job = opened.job
    c = opened.commitment
    products = {}
    matrices = {}
    for claim, (label, ca, sa, cb, sb) in zip(c.products, paths, strict=True):
        a = EncodedMatrix(np.load(ca, mmap_mode="c"), np.load(sa, mmap_mode="c"))
        b = EncodedMatrix(np.load(cb, mmap_mode="c"), np.load(sb, mmap_mode="c"))
        matrices[label] = b
        products[claim] = (label, CommittedProduct(job.header, job.weights_keys, a, b))
    verifier = _verifier(DeclaredWeights(matrices))
    verifier.issuer.remember(job)
    verifier._open[name] = opened
    verifier._lock = lock
    _STATE = (verifier, c, name, products, now)


def _open(item):
    index, path = item
    v, c, name, products, now = _STATE
    claim, row, col = c.tile(index)
    label, p = products[claim]
    proof = p.proof(row, col)
    encoded = proof.encode()
    payload = {
        "commitment": name,
        "index": index,
        "plain_proof": encoded,
        "path": path,
    }
    verdict = v.open(payload, now=now)
    if verdict.accepted:
        status = "matched" if verdict.hashed else "disclosed_zero"
    elif verdict.reason == "the tile's hash is not the committed one":
        digest, err = proof.tile_hash(c.header)
        if err:
            raise RuntimeError(err)
        status = "digest_mismatch" if digest is not None else "policy_no_hash"
    else:
        status = verdict.check
    return label, asdict(verdict), status, len(encoded)


def _verify(v, job, c, tree, products, workers, log, simulated):
    name = c.digest().hex()
    params = {
        "mining_job": job.message().to_dict(),
        "root": tree.root.hex(),
        "products": [claim.to_dict() for claim in c.products],
    }
    submitted = time.time() - job.issued_at
    commit = v.commit(params, now=job.issued_at + 1 if simulated else None)
    at_open = job.issued_at + 2 if simulated else None
    result = {
        "simulated": simulated,
        "accepted": commit.accepted,
        "reason": commit.reason,
        "check": commit.check,
        "commit_arrival_s": 1 if simulated else submitted,
        "credited_macs": 0,
        "complete": False,
        "expired": commit.check == "on_time",
    }
    log(dict(event="credit_commit", job=job.job_id, **result))
    if not commit.accepted:
        return result
    if commit.commitment != name or c.work != commit.work or c.tiles != commit.tiles:
        raise RuntimeError("verifier and sender disagree on commitment")
    picks = Counter(c.picks(v.picks))
    indices = sorted(picks)
    ctx = mp.get_context("forkserver")
    # Preloading native verification in the forkserver can strand Rayon threads.
    ctx.set_forkserver_preload([])
    start = time.perf_counter()
    # Share the verifier's pending draws and lock. Every CPU worker calls
    # the standard verifier with a complete proof and the original path.
    with ctx.Manager() as manager:
        opened = v._open[name]
        pending = Counter(opened.commitment.picks(v.picks))
        if pending != picks:
            raise RuntimeError("verifier and prover disagree on draw indices")
        opened.unopened = manager.dict(pending)
        v._lock = ctx.Lock()
        initargs = (opened, v._lock, name, products, at_open)
        data = [(index, [h.hex() for h in tree.path(index)]) for index in indices]
        with ctx.Pool(workers, initializer=_initialize, initargs=initargs) as pool:
            results = pool.map_async(_open, data, chunksize=4).get(timeout=240)
        left = dict(opened.unopened)
    done = time.perf_counter() - start
    logs = [asdict(commit)]
    failures = []
    counts, draws = defaultdict(Counter), defaultdict(Counter)
    for index, (label, verdict, status, _) in zip(indices, results, strict=True):
        if verdict["tile"] != index or verdict["accepted"] != (index not in left):
            raise RuntimeError("inconsistent opening ledger")
        counts[label][status] += 1
        draws[label][status] += picks[index]
        if verdict["accepted"]:
            if verdict["draws"] != picks[index]:
                raise RuntimeError("incorrect draw multiplicity")
        elif len(failures) < 8:
            failures.append(dict(index=index, label=label, status=status, reason=verdict["reason"]))
        logs.append(verdict)
    work = CommittedWork(logs)
    if (name in work.complete) != (not left) or (left and work.credited() != 0):
        raise RuntimeError("inconsistent completion or credit")
    result.update(
        complete=name in work.complete,
        credited_macs=work.declared_credit(),
        distinct_picks=len(indices),
        accepted_openings=len(work.opened),
        unresolved=len(left),
        unresolved_draws=sum(left.values()),
        bad_draws=work.bad_draws[name],
        expired=any(x[2] == "on_time" for x in results),
        max_open_arrival_s=max(o["job_age_s"] for o in logs[1:]),
        opening_seconds=done,
        base64_bytes=sum(x[3] for x in results),
        failures=failures,
        openings=dict(counts),
        draws=dict(draws),
    )
    return result


def run_credit(cases, gpu, log, *, workers=None):
    """Check one group of (label, EncodedMatrix A, EncodedMatrix B) products.

    gpu(job, label, A, B) returns the full 4-by-64 tile grid as row-major
    bytes. The verifier declares the supplied encoded B matrices up front.
    """
    cases = tuple(cases)
    if not cases or len({label for label, _, _ in cases}) != len(cases):
        raise ValueError("expected uniquely named products")
    workers = _cpu_count() if workers is None else workers
    weights = DeclaredWeights({label: b for label, _, b in cases})
    # Trigger kernel specialization on an unrelated job.
    warm_job = _verifier(weights).issue()
    for label, a, b in cases:
        gpu(warm_job, label, a, b)
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    with TemporaryDirectory(prefix="cpu-commit-") as folder:
        paths = []
        for i, (label, a, b) in enumerate(cases):
            files = []
            for j, plane in enumerate((a.codes, a.scales, b.codes, b.scales)):
                path = Path(folder) / f"{i}-{j}.npy"
                np.save(path, plane)
                files.append(path)
            paths.append((label, *files))
        return _trial(cases, gpu, log, workers, weights, paths)


def _trial(cases, gpu, log, workers, weights, paths):
    v = _verifier(weights)
    products, leaves, nominal = {}, [], {}
    job = v.issue()
    for label, a, b in cases:
        raw = gpu(job, label, a, b)
        if torch.is_tensor(raw):
            raw = raw.detach().cpu().numpy()
        raw = bytes(raw)
        prod = CommittedProduct(job.header, job.weights_keys, a, b)
        sample = prod.proof(0, 0)
        claim = ProductClaim(*sample.shape, sample.activation_roots, sample.weight_roots, sample.weights_key)
        if len(raw) != 32 * claim.tiles or claim in products or claim.work != claim.m * claim.n * claim.k:
            raise ValueError(f"wrong or duplicate digest grid for {label}")
        leaves.extend(raw[i : i + 32] for i in range(0, len(raw), 32))
        products[claim] = (label, prod)
        nominal[label] = dict(shape=sample.shape, tiles=claim.tiles, physical_macs=claim.work)
    tree = HashTree(leaves)
    c = Commitment(job.header, tree.root, tuple(products))
    live = _verify(v, job, c, tree, paths, workers, log, False)
    wall_s = time.time() - job.issued_at
    replay = None
    if live["expired"]:
        other = _verifier(weights)
        other.issuer.remember(job)
        replay = _verify(other, job, c, tree, paths, workers, log, True)
    return dict(
        job=job.job_id,
        commitment=c.digest().hex(),
        workers=workers,
        nominal=nominal,
        commit_deadline_s=v.issuer.max_age_s,
        open_deadline_s=v.issuer.keep_s,
        tiles=c.tiles,
        physical_macs=c.work,
        zero_leaves=leaves.count(NO_HASH),
        picks=v.picks,
        live=live,
        simulated_replay=replay,
        live_wall_s=wall_s,
    )
