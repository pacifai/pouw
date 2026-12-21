"""In-process long verifier with full digest submission and live-MAC sampling."""

import gc
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import torch
from blake3 import blake3
from miner_base.protocol import LABEL_KEY_A, subkey

from pouw.upstream import EncodedMatrix, JobHeader, Target
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.summary import CommittedWork

from .full_layout import DENSE, DOMAIN, HEADS, PICKS, SPLIT_DOMAIN, Manifest, child, child_prefix, draw, encode, require
from .full_policy import Policy
from .full_split import aggregate, partition

GIB = 1 << 30
KA = subkey(LABEL_KEY_A)


def matrix(ac, asc):
    return EncodedMatrix(ac.cpu().contiguous().numpy(), asc.view(torch.uint16).cpu().contiguous().numpy())


def available():

    free = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            free = int(line.split()[1]) * 1024
    try:
        path = Path("/sys/fs/cgroup")
        limit = int((path / "memory.max").read_text())
        used = int((path / "memory.current").read_text())
        reclaim = next(
            int(s.split()[1]) for s in (path / "memory.stat").read_text().splitlines() if s.startswith("inactive_file ")
        )
        free = min(free, limit - used + reclaim)
    except (ValueError, OSError, StopIteration):
        pass
    return free


def host(t):
    # Same-stream copies finish before the verifier reads any submitted data.
    if t.device.type == "cpu":
        return t
    dest = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
    dest.copy_(t, non_blocking=True)
    return dest


@dataclass
class Submission:
    layout: object
    roots: object
    hashes: object
    declared: bytes
    source: object

    def consume(self, h, indices=None):
        # The verifier receives the entire immutable digest transcript. No
        # prover-supplied sibling paths or unauthenticated post-pick digests.
        b = self.layout
        h.update(len(b.payload).to_bytes(4, "little"))
        h.update(b.payload)
        h.update(self.declared)
        roots, hashes = self.roots, self.hashes
        if indices is not None:
            h.update(encode(indices))
            roots, hashes = roots[indices], hashes[indices]
        h.update(roots.numpy().reshape(-1))
        h.update(hashes.numpy().reshape(-1))

    def open(self, raw, observed, domain=DOMAIN):
        b = self.layout
        indices = sorted({idx for idx, _, _ in observed})
        mats = {}
        prefix = child_prefix(raw, b, domain)
        if b.dynamic:
            ac, asc, bc, bs = [x.contiguous().cpu() for x in self.source(indices)]
            require(
                ac.shape == (len(indices), b.m, b.k) and bc.shape == (len(indices), b.n, b.k),
                "wrong attention evidence",
            )
            for q, idx in enumerate(indices):
                mats[idx] = (matrix(ac[q], asc[q]), matrix(bc[q], bs[q]))
        else:
            ac, asc = self.source
            if ac.is_cuda:
                # Exactly the selected activation groups are copied to the host.
                at = torch.as_tensor(indices, device=ac.device)
                ac, asc = ac.index_select(0, at).cpu(), asc.index_select(0, at).cpu()
                mats = {i: (matrix(ac[q], asc[q]), None) for q, i in enumerate(indices)}
            else:
                mats = {i: (matrix(ac[i], asc[i]), None) for i in indices}
        for idx, row, col in observed:
            a, w = mats[idx]
            roots = self.roots[idx].numpy().tobytes() + self.declared
            digest = self.hashes[idx, row // 4, col // 64].numpy().tobytes()
            yield (child(raw, prefix, idx), (b.layer, b.name), a, w, roots, row, col, digest)


def commit(raw, session, seq, submissions):
    transcript = blake3(DOMAIN + b"submission" + session + seq.to_bytes(8, "little") + raw)
    work = Counter()
    for s in submissions:
        s.consume(transcript)
        work.update(s.layout.work)
    return transcript.digest(), work


def select(root, submissions):
    ends = list(accumulate(s.layout.total for s in submissions))
    selected = defaultdict(dict)
    for j, mac in draw(root, ends):
        key, tag = submissions[j].layout.pick(mac)
        by_tag = selected[j].setdefault(key, Counter())
        by_tag[tag] += 1
    return selected


def verdict(issued, arrived, work, metadata, checks, *, record_late=False):
    require(len(checks) == len(metadata), "missing worker verdicts")
    outcomes = Counter()
    draws = defaultdict(Counter)
    late_outcomes = Counter()
    late_draws = defaultdict(Counter)
    examples = []
    latest = 0.0
    for (j, key, tags), (state, reason, received, size) in zip(metadata, checks, strict=True):
        age = received - issued
        require(state in ("match", "zero", "policy", "roots", "mismatch", "invalid"), "unknown opening verdict")
        if not 0 <= age <= 60:
            if record_late:
                late_outcomes[state] += 1
                for tag, n in tags.items():
                    late_draws[tag][state] += n
            state = "late"
        if state not in ("match", "zero") and len(examples) < 6:
            examples.append(dict(batch=j, coord=key, outcome=state, reason=str(reason)[:160]))
        latest = max(latest, age)
        outcomes[state] += 1
        for tag, n in tags.items():
            draws[tag][state] += n
    require(sum(sum(v.values()) for v in draws.values()) == PICKS, "incorrect pick multiplicity")
    missing = len(checks) - outcomes["match"] - outcomes["zero"]
    bad = sum(v["zero"] for v in draws.values())
    accepted = 0 <= arrived - issued <= 15
    complete = accepted and not missing
    credit = sum(work.values()) * (1 - CommittedWork.bad_share(bad, PICKS)) if complete else 0.0
    return dict(
        accepted=accepted,
        complete=complete,
        commit_age_s=arrived - issued,
        max_open_age_s=latest,
        picks=PICKS,
        distinct=len(checks),
        unresolved=missing,
        bad_draws=bad,
        statuses=outcomes,
        draws=draws,
        examples=examples,
        work=work,
        credited=credit,
        proof_bytes=sum(r[3] for r in checks),
        **({"late_outcomes": late_outcomes, "late_draws": late_draws} if record_late else {}),
    )


class Ledger:
    def __init__(self, log, end, *, batch, length, outputs, diagnostics=None, policy=Policy(), split=False):
        require(not (split and diagnostics is not None), "PV diagnostic requires joint commitments")
        self.split = split
        self.domain = SPLIT_DOMAIN if split else DOMAIN
        self.diagnostics = diagnostics
        self.capture_pv = diagnostics is not None
        self.log = log
        self.end = end
        self.length = length
        self.policy = policy
        self.plan = Manifest(batch, length, outputs, policy)
        self.target = Target.for_win_probability(1e-12, 4096)
        self.master = JobIssuer(self.target, 5, 15, 300).current().message()
        self.key = self.master.listed_weights_keys()[0]
        self.window = None
        self.seq = 0
        self.windows = []
        self.audited = Counter()
        self.reports = []
        self.workers = None
        self.pending = None
        self.offload = True
        self.batch = batch

    def ready(self, p, token_hashes):
        from .full_worker import Workers

        # The engine emptied the general cache after graph capture. Slack in
        # those private pools is unavailable to the live proof window.
        self.pool_slack = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        start = time.monotonic()
        require(self.workers is None and len(set(token_hashes)) == self.batch, "bad input inventory")
        declared = {}
        for block in p.blocks.values():
            if block.p.name not in self.policy.prefill and block.p.name not in self.policy.decode:
                continue
            x = block.prepared
            declared[block.p.layer, block.p.name] = matrix(x.codes, x.scales)
        expected = {(i, name) for i in range(32) for name in DENSE} | {(i, "head") for i in HEADS}
        expected = {k for k in expected if k[1] in self.policy.prefill or k[1] in self.policy.decode}
        require(set(declared) == expected, "missing weight declaration")
        self.log(dict(event="preparing_cpu", available_bytes=available(), matrices=len(declared)))
        self.workers = Workers(declared)
        self.workers.prepare(self.key.raw)
        self.roots = self.workers.roots
        require(set(self.roots) == expected and all(len(v) == 64 for v in self.roots.values()), "bad declared roots")
        self.session = blake3(
            self.domain
            + encode([self.plan.schedule, token_hashes, self.policy.as_dict()])
            + self.key.raw
            + b"".join(self.roots[k] for k in sorted(expected))
        ).digest()
        del declared
        gc.collect()
        free = available()
        self.cpu_limit = min(58 * GIB, max(2 * GIB, int(0.58 * (free - 10 * GIB))))
        require(free >= 10 * GIB, "insufficient CPU memory to retain openings")
        self.log(
            dict(
                event="ledger_ready",
                policy=self.policy.as_dict(),
                seconds=time.monotonic() - start,
                free=free,
                session=self.session.hex(),
                schedule=self.plan.schedule,
                expected=self.plan.expected,
                cpu_limit=self.cpu_limit,
                picks=PICKS,
                layout=self.domain.decode(),
            )
        )

    def step(self, index, entries):
        self.plan.start(index, entries)

    def layer(self, step, i):
        require(self.pending is None, "unrecorded operation")
        active = self.plan.next_layer(step, i)
        if self.window is not None:
            # A layer is indivisible. Do not extend the deadline after slow launches.
            close = time.time() - self.issued >= 9.0 or self.cpu >= self.cpu_limit
            if self.gpu > self.gpu_limit or close:
                self.flush()
        if not active:
            return
        if self.window is None:
            if self.end - time.monotonic() < 80:
                self.log(dict(event="budget_stop", step=step, layer=i))
                raise TimeoutError("remaining time insufficient for a live window")
            free, total = torch.cuda.mem_get_info()
            free += max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated() - self.pool_slack)
            self.gpu_limit = max(256 << 20, min(9 * GIB, free - 5 * GIB))
            self.gpu = self.cpu = 0
            self.window = []
            self.first = (step, i)
            self.issued = time.time()
            self.raw = JobHeader.new(self.key, self.target.bits, self.issued).raw
        self.last = (step, i)

    def keys(self, i, name, coords, padded):
        require(self.pending is None and self.window is not None, "unrecorded operation or missing challenge")
        b = self.plan.take(i, name, coords, padded)
        prefix = child_prefix(self.raw, b, self.domain)
        base = self.raw[:36] + prefix
        tail = self.raw[68:]
        data = bytearray(
            b"".join(blake3(base + j.to_bytes(8, "little") + tail, key=KA).digest() for j in range(padded))
        )
        self.pending = b
        return torch.frombuffer(data, dtype=torch.uint8).view(padded, 32).to("cuda", non_blocking=True)

    def record(self, i, name, coords, r, source=None, retained_bytes=0):
        b = self.pending
        require(
            b is not None and (b.layer, b.name, b.coords) == (i, name, tuple(map(tuple, coords))),
            "launch order changed",
        )
        n = b.size
        require(r.hashes[:n].shape == b.grid and r.hashes.dtype == torch.uint8, "missing digest grid")
        if b.dynamic:
            roots = r.plane_roots[:n]
            declared = b""
            require(source is not None, "missing attention evidence")
            if isinstance(retained_bytes, tuple):
                self.gpu += retained_bytes[0]
                self.cpu += retained_bytes[1]
            else:
                self.gpu += retained_bytes
        else:
            roots = r.a_roots[:n]
            declared = self.roots[i, name]
            require(
                r.codes[:n].shape == (n, b.m, b.k) and r.scales[:n].shape == (n, b.m, b.k // 8), "dense operand lost"
            )
            source = (host(r.codes[:n]), host(r.scales[:n]))
            self.cpu += sum(t.nbytes for t in source)
        require(roots.shape == (n, 128 if b.dynamic else 64) and roots.dtype == torch.uint8, "wrong operand roots")
        entry = Submission(b, host(roots), host(r.hashes[:n]), declared, source)
        self.window.append(entry)
        self.cpu += entry.hashes.nbytes + entry.roots.nbytes
        self.pending = None

    def end_step(self, index):
        require(self.pending is None, "missing product evidence")
        self.plan.end(index)

    def flush(self):
        flush_start = time.perf_counter()
        require(self.pending is None and self.window, "incomplete statement")
        torch.cuda.synchronize()
        if self.split:
            root, roots, groups = partition(self.raw, self.session, self.seq, self.first, self.last, self.window)
        else:
            root, work = commit(self.raw, self.session, self.seq, self.window)
        arrived = time.time()
        if self.split:
            selections = {key: group.picks(bytes.fromhex(roots[key]), self.window) for key, group in groups.items()}
        else:
            selections = {None: select(root, self.window)}
        self.log(
            dict(
                event="sealed",
                window=self.seq,
                first=self.first,
                last=self.last,
                seconds=arrived - self.issued,
                batches=len(self.window),
                selected=len({j for picked in selections.values() for j in picked}),
                **({"commitments": roots} if self.split else {}),
                host_bytes=self.cpu,
                device_bytes=self.gpu,
                root=root.hex(),
                remaining=self.end - time.monotonic(),
            )
        )
        tasks = []
        metadata = []
        observations = []
        if self.capture_pv:
            from .pv_observe import describe, observe
        ranges = {}
        for key, picked in selections.items():
            start = len(tasks)
            for j, indices in picked.items():
                s = self.window[j]
                tasks.extend(s.open(self.raw, indices, self.domain))
                if self.capture_pv:
                    observations.extend(describe(s, k, v) for k, v in indices.items())
                metadata.extend((j, k, v) for k, v in indices.items())
            require(len(metadata) == len(tasks) > start, "missing selected openings")
            ranges[key] = slice(start, len(tasks))
        torch.cuda.synchronize()
        built = time.time()
        self.window.clear()
        checks = self.workers.check(self.key.raw, tasks, diagnose=self.capture_pv, submit_first=self.split)
        require(len(checks) == len(tasks), "incorrect number of worker verdicts")
        if self.split:
            reports = {}
            for key, indices in ranges.items():
                v = verdict(
                    self.issued, arrived, groups[key].work, metadata[indices], checks[indices], record_late=True
                )
                reports[key] = dict(root=roots[key], **v)
            report = aggregate(reports)
        else:
            report = verdict(self.issued, arrived, work, metadata, checks)
        cpu_by_product = Counter()
        for (_, _, tags), cpu in zip(metadata, self.workers.cpu_seconds, strict=True):
            require(len(tags) == 1, "ambiguous opening phase")
            cpu_by_product[next(iter(tags))] += cpu
        self.timing.flush()
        if self.capture_pv:
            observe(self.diagnostics, self.seq, root, self.issued, observations, metadata, checks, tasks)
        self.audited.update(report["work"])
        self.reports.append(report)
        self.log(
            dict(
                event="verdict",
                window=self.seq,
                first=self.first,
                last=self.last,
                root=root.hex(),
                assemble_s=built - arrived,
                worker_cpu_s=dict(cpu_by_product),
                flush_s=time.perf_counter() - flush_start,
                flush_in_step=self.executing_step,
                wall_s=time.time() - self.issued,
                remaining=self.end - time.monotonic(),
                **report,
            )
        )
        self.seq += 1
        self.window = None

    def summary(self):
        expected = sum(self.plan.expected.values())
        paid = sum(x["credited"] for x in self.reports)
        complete = sum(x["complete"] for x in self.reports)
        by_phase = Counter()
        for window in self.reports:
            parts = window["commitments"].values() if "commitments" in window else (window,)
            for r in parts:
                for tag, m in r["work"].items():
                    by_phase[tag] += m * r["credited"] / sum(r["work"].values())
        return dict(
            windows=len(self.reports),
            completed=complete,
            credited=paid,
            credited_fraction=paid / expected,
            policy=self.policy.as_dict(),
            selected=self.plan.selected,
            expected=self.plan.expected,
            audited=self.audited,
            proportional_credit=by_phase,
            products=self.plan.products,
            steps=self.plan.index + int(self.plan.closed),
            schedule=self.plan.schedule,
            distinct=sum(r["distinct"] for r in self.reports),
            unresolved=sum(r["unresolved"] for r in self.reports),
        )

    def finish(self):
        self.plan.finish()
        if self.window:
            self.flush()
        require(self.audited == self.plan.selected, "missing work in finalized ledger")
        self.log(dict(event="full_credit", **self.summary()))

    def close(self):
        if self.workers:
            self.workers.close()
