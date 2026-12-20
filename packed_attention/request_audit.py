"""Independent upstream opening replay for one complete greedy vLLM generation."""

import multiprocessing
import random
import secrets
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from time import perf_counter

from miner_base.block_submission import PrebuiltCommitment
from miner_base.commitment import commit_planes
from miner_base.protocol import a_keys, commitment_keys, noise_seed_b

from pouw.upstream import CommittedProduct, EncodedMatrix

from .audit import check_launch
from .isolated import audit_workers, child, cpu_array
from .parallel_audit import _initialize_worker
from .request_ops import DENSE, EXPECTED, NAMES, STEPS, B, coords, guard


def opening(prod, owner, hashes, row, col):
    from pearl_mining import diagnose_jackpot_policy_v4

    p = prod.proof(row * 4, col * 64)
    digest, err = p.tile_hash(prod.header)
    if err:
        raise ValueError(err)
    if digest is None:
        return diagnose_jackpot_policy_v4(prod.header.upstream(), p.plain)[:750] or "rejected by policy"
    if digest != hashes[row, col].tobytes():
        raise ValueError(f"GPU and CPU digests differ at {row}/{col}")
    return None


def product(master, key, tag, step, lane, j, ac, asc, w, owner, shared=None):
    header = child(master, tag, coords(step, lane, j))
    ka, kb = commitment_keys(header.raw, key.raw)
    a = EncodedMatrix(ac, asc)
    if shared is None:
        prod = CommittedProduct(header, (key,), a, w)
    else:
        # The same model weight planes and weights key serve all 16 requests
        # and nine steps. Reuse the B tree independently computed on the CPU.
        prod = copy(shared)
        if prod.weights_key != key or prod._config.common_dim != ac.shape[1]:
            raise RuntimeError("weight tree mismatch")
        prod.header = header
        prod.shape = (len(ac), shared.shape[1])
        prod._a = a.planes()
        prod._a_tree = PrebuiltCommitment(commit_planes(prod._a, ka, prod._config.a_hash_id), ka)
    cfg = prod._config
    seed = noise_seed_b(prod._b_tree.commitment.digest, kb, cfg.p_b(prod.shape[1]))
    got = a_keys(prod._a_tree.commitment.digest, seed, ka, cfg.p_a(len(ac))).jackpot_key
    if got != owner.tobytes():
        raise RuntimeError(f"commitment mismatch for {tag=} {step=} {lane=} {j=}")
    return prod


def dense_checks(master, key, tag, planes, steps, extra, sample_seed=None):
    weight = EncodedMatrix(*planes)
    # Matched audit coordinates across variants. Never used by the prover.
    draw = secrets.randbelow if sample_seed is None else random.Random(f"{sample_seed}/{tag}").randrange
    shared = None
    bad = []
    checked = Counter()
    for step, (c, s, keys, hashes) in enumerate(steps):
        for j in range(B):
            prod = product(master, key, tag, step, 0, j, c[j], s[j], weight, keys[j], shared)
            shared = prod
            row = draw(len(c[j]) // 4)
            col = draw(prod.shape[1] // 64)
            for index, candidate in enumerate([col] + (extra if not j and not step else [])):
                error = opening(prod, keys[j], hashes[j], row, candidate)
                if error:
                    bad.append((tag, step, j, row, candidate, error, bool(index)))
            checked["dense_decode" if step else "dense_prefill"] += 1
    return checked, bad


def attention_checks(master, key, tag, step, lane, start, inputs):
    bad = []
    checked = Counter()
    name = EXPECTED[tag].name
    for j, (ac, asc, keys, h, bc, bs) in enumerate(zip(*inputs, strict=True), start):
        prod = product(master, key, tag, step, lane, j, ac, asc, EncodedMatrix(bc, bs), keys)
        for row in range(len(ac) // 4):
            for col in range(2):
                if not step and name == "qk" and row < 64 and col == 1:
                    continue
                error = opening(prod, keys, h, row, col)
                if error:
                    bad.append((tag, step, lane, j, row, col, error))
                checked[name + ("_decode" if step else "_prefill")] += 1
    return checked, bad


def planes(r):
    return tuple(cpu_array(x) for x in (r.codes, r.scales, r.owners, r.hashes))


def replay(prover, frames, log, *, report_rejections=False, sample_seed=None):
    if len(frames) != STEPS:
        raise RuntimeError("incomplete reference")
    for t, frame in enumerate(frames):
        guard(t, frame, prover.dense_only)
    start = perf_counter()
    workers = min(audit_workers(), 22)
    log(dict(event="audit_start", workers=workers))
    checked, fail = Counter(), Counter()
    by_phase, extra_fail = Counter(), Counter()
    examples = []
    pending = deque()

    def drain(keep):
        while len(pending) > keep:
            tally, bad = pending.popleft().result()
            checked.update(tally)
            for b in bad:
                name = EXPECTED[b[0]].name
                fail[name] += 1
                if b[-1] is True:
                    extra_fail[name] += 1
                else:
                    by_phase[name + ("_decode" if b[1] else "_prefill")] += 1
            if bad and len(examples) < 8:
                examples.extend(bad[: 8 - len(examples)])

    def report(stage, index):
        log(
            dict(
                event="request_replay",
                stage=stage,
                index=index,
                checked=dict(checked),
                rejected=dict(fail),
                rejected_by_phase=dict(by_phase),
                rejected_extra=dict(extra_fail),
                examples=examples[:8],
                seconds=perf_counter() - start,
            )
        )

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_initialize_worker
    ) as pool:
        # Interleave prefill and decode by layer. Never infer decode coverage
        # from a prefill or credit padded positions as live.
        for i in range(0 if prover.dense_only else 32):
            for t, frame in enumerate(frames):
                for (tag, lane), r in frame.items():
                    p = EXPECTED[tag]
                    if p.name not in NAMES or p.layer != i:
                        continue
                    bc, bs, total = r.other
                    check_launch(total, r.hashes, r.owners, causal_only=(not t and p.name == "qk"))
                    raw = (*planes(r), cpu_array(bc), cpu_array(bs))
                    size = 4 if t else 1
                    for j in range(0, B, size):
                        chunk = tuple(a[j : j + size] for a in raw)
                        pending.append(pool.submit(attention_checks, prover.master, prover.key, tag, t, lane, j, chunk))
                        drain(workers * 3)
            if (i + 1) % 4 == 0 or i == 0:
                drain(0)
                report("attention", i + 1)
        drain(0)
        for index, (tag, block) in enumerate(prover.blocks.items(), 1):
            w = block.prepared
            b = tuple(cpu_array(x) for x in (w.codes, w.scales))
            steps = [planes(f[tag, 0]) for f in frames]
            pending.append(
                pool.submit(
                    dense_checks, prover.master, prover.key, tag, b, steps, prover.differences.get(tag, []), sample_seed
                )
            )
            drain(workers)
            if index % 32 == 0:
                report("dense_submitted", index)
        drain(0)
    report("final", len(DENSE))
    decode = (STEPS - 1) * B * 32 * 2 * 2
    expected = dict(
        qk_prefill=32 * B * 192,
        pv_prefill=32 * B * 256,
        qk_decode=decode,
        pv_decode=decode,
        dense_prefill=B * len(DENSE),
        dense_decode=B * len(DENSE) * (STEPS - 1),
    )
    if prover.dense_only:
        expected = {k: v for k, v in expected.items() if k.startswith("dense_")}
    if checked != expected or (fail and not report_rejections):
        raise RuntimeError(f"unsatisfied audit: {checked=} {fail=} {examples=}")
    return dict(
        checked=dict(checked),
        rejected=dict(fail),
        rejected_by_phase=dict(by_phase),
        rejected_extra=dict(extra_fail),
        extra_weight_checks=sum(map(len, prover.differences.values())),
        seconds=perf_counter() - start,
    )
