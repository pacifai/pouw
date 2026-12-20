"""CPU opening workers for the long, in-process H100 benchmark.

The prover serializes the four opened planes as ordinary V4 proofs. The
verifier decodes each one, checks its statement, then calls upstream's
numerical verifier. The caller owns the issued job, leaf, picks and clock
checks. Arrival is measured after proof construction and before decoding.
"""

import base64
import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing.reduction import DupFd
from pathlib import Path

import numpy as np
import torch
from miner_base.protocol import Device, MiningConfiguration, commitment_keys

from pouw.upstream import GPU_FORMAT, EncodedMatrix, JobHeader, Proof, WeightsKey
from pouw.upstream.proofs import GPU_LEAF_BYTES, PlaneTree

_DYNAMIC = {"qk", "pv"}
_ENV = ("RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def _cpu_count():
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = map(int, Path("/sys/fs/cgroup/cpu.max").read_text().split())
        n = min(n, (quota + period - 1) // period)
    except (OSError, ValueError):
        pass
    return max(1, min(22, n))


def _initialize():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in _ENV:
        os.environ[name] = "1"
    torch.set_num_threads(1)


def _validate(a):
    if not isinstance(a, EncodedMatrix) or a.codes.ndim != 2 or a.codes.dtype != np.int8:
        raise ValueError("expected a matrix of int8 codes")
    m, k = a.shape
    if m < 1 or k < 1024 or k % 512 or a.scales.dtype != np.uint16 or a.scales.shape != (m, k // 8):
        raise ValueError("expected BF16 scale bits for each group of eight codes")


def _make_trees(a, key):
    return PlaneTree(a.codes, key), PlaneTree(a.scales, key)


def _prepare(args):
    directory, index, raw = args
    if index is None:
        # Prewarm the entire CPU pool even for a small or dynamic-only fixture.
        return None
    folder = Path(directory)
    roots = b""
    with (folder / f"{index}-nodes").open("wb") as fp:
        for plane in ("codes", "scales"):
            array = np.load(folder / f"{index}-{plane}.npy", mmap_mode="r")
            tree = PlaneTree(array, WeightsKey(raw).merkle_key)
            roots += tree._layers[-1]
            fp.writelines(tree._layers)
    return roots


class _SharedPlane(PlaneTree):
    """Use PlaneTree's opening logic on the same layers shared by all workers."""

    def __init__(self, array, nodes, offset=0):
        self._bytes = array.reshape(-1).view(np.uint8)
        self._rows, self._row_bytes = array.shape[0], array.shape[1] * array.itemsize
        n = (array.nbytes + GPU_LEAF_BYTES - 1) // GPU_LEAF_BYTES
        self._layers = []
        while True:
            layer = nodes[offset : offset + n * self.HASH]
            if len(layer) != n * self.HASH:
                raise ValueError("truncated weight tree")
            self._layers.append(layer)
            offset += len(layer)
            if n == 1:
                break
            n = (n + 1) // 2
        self.end = offset


@lru_cache(maxsize=160)
def _weight(directory, index, raw):
    # Each preparation has its own directory and key. Store compact hash
    # layers as memoryview slices so a worker never copies the model.
    folder = Path(directory)
    with (folder / f"{index}-nodes").open("rb") as f:
        views = memoryview(np.memmap(f, dtype=np.uint8, mode="r"))
    codes, scales = (np.load(folder / f"{index}-{suffix}.npy", mmap_mode="r") for suffix in ("codes", "scales"))
    x = _SharedPlane(codes, views)
    y = _SharedPlane(scales, views, x.end)
    if y.end != len(views):
        raise ValueError("unexpected end of weight tree")
    return codes.shape, (x, y)


def _encode(key, shape, left, right, row, col):
    """Standard V4 job tuple, empty ancestor chain, four planes and no MoE."""
    m, n, k = shape
    config = MiningConfiguration(Device.HOPPER, k, GPU_FORMAT.noise_rank, 4, 64)
    job = key + config.p_b(n) + config.p_a(m)
    a, b = range(row, row + 4), range(col, col + 64)
    fields = [len(job).to_bytes(8, "little"), job, bytes(8)]
    for x, y in zip(left, right, strict=True):
        fields.extend((x.open(a).packed(), y.open(b).packed()))
    fields.append(bytes(1))
    return base64.b64encode(b"".join(fields)).decode("ascii")


def _verify(encoded, raw, header, shape, roots, row, col, digest, dynamic, *, diagnose=False):
    proof = Proof.decode(encoded)
    if (
        proof.shape != shape
        or proof.weights_key.raw != raw
        or proof.rows != list(range(row, row + 4))
        or proof.cols != list(range(col, col + 64))
        or proof.format != GPU_FORMAT
        or proof.is_moe
    ):
        return "invalid", "opening differs from picked statement"
    planes = proof.activation_roots + proof.weight_roots
    if b"".join(planes) != roots:
        if diagnose:
            labels = ("A codes", "A scales", "B codes", "B scales")
            bad = [labels[i] for i, root in enumerate(planes) if root != roots[i * 32 : (i + 1) * 32]]
            return "roots", "mismatched plane roots: " + ", ".join(bad)
        return "roots", "opening differs from committed plane roots"
    job = JobHeader(header)
    got, error = proof.tile_hash(job)
    if error:
        return "invalid", error if diagnose else error[:240]
    if got is None:
        disclosed = digest == bytes(32) and not dynamic
        state = "zero" if disclosed else "policy"
        if diagnose:
            from pouw.upstream.policy import policy_rejection

            return state, policy_rejection(proof, job)
        return state, "disclosed dense policy rejection" if disclosed else "inadmissible tile"
    return ("match", "") if got == digest else ("mismatch", "GPU and CPU digests differ")


def _matrix(data, ref):
    offset, rows, k = ref
    middle = offset + rows * k
    codes = data[offset:middle].view(np.int8).reshape(rows, k)
    scales = data[middle : middle + rows * k // 4].view(np.uint16).reshape(rows, k // 8)
    return EncodedMatrix(codes, scales)


def _open_group(args):
    directory, raw, fd, tasks, diagnose = args
    with os.fdopen(fd.detach(), "rb") as f:
        data = np.memmap(f, dtype=np.uint8, mode="r")
    return _build_group(directory, raw, data, tasks, diagnose=diagnose)


@dataclass(frozen=True)
class _Submitted:
    received: float
    size: int
    statement: tuple


def _submit_group(args):
    directory, raw, operands, tasks, path = args
    data = np.memmap(operands, dtype=np.uint8, mode="r")
    # A successful unbuffered write makes all bytes available to the verifier.
    with path.open("xb", buffering=0) as proofs:
        return _build_group(directory, raw, data, tasks, proofs=proofs)


def _build_group(directory, raw, data, tasks, *, diagnose=False, proofs=None):
    previous = None
    result = []
    for idx, header, weight, a, b, roots, row, col, digest in tasks:
        begin = time.process_time()
        submitted, size = None, 0
        try:
            statement = (header, weight, a, b)
            if statement != previous:
                ka, kb = commitment_keys(header, raw)
                x = _matrix(data, a)
                left = _make_trees(x, ka)
                if b is not None:
                    y = _matrix(data, b)
                    (n, k), right = y.shape, _make_trees(y, kb)
                else:
                    (n, k), right = _weight(directory, weight, raw)
                if x.shape[1] != k:
                    raise ValueError("dimension mismatch")
                shape = x.shape[0], n, k
                previous = statement
            if row % 4 or col % 64 or not 0 <= row <= shape[0] - 4 or not 0 <= col <= shape[1] - 64:
                raise ValueError("invalid opening corner")
            encoded = _encode(raw, shape, left, right, row, col)
            size = len(encoded)
            expected = (header, shape, roots, row, col, digest, b is not None)
            if proofs is not None:
                if proofs.write(encoded.encode("ascii")) != size:
                    raise OSError("short opening submission")
                pending = _Submitted(time.time(), size, expected)
                result.append((idx, pending, time.process_time() - begin))
                continue
            submitted = time.time()
            status, reason = _verify(encoded, raw, *expected, diagnose=diagnose)
        except (ValueError, TypeError, OverflowError) as exc:
            previous = None
            status, reason = "invalid", str(exc)[:240]
        result.append((idx, (status, reason, submitted or time.time(), size), time.process_time() - begin))
    return result


def _verify_group(args):
    path, raw, submitted, diagnose = args
    result = []
    with path.open("rb") as proofs:
        for idx, item, cpu in submitted:
            if not isinstance(item, _Submitted):
                # A failed construction already has its final invalid verdict.
                result.append((idx, item, cpu))
                continue
            begin = time.process_time()
            encoded = proofs.read(item.size)
            if len(encoded) != item.size:
                raise ValueError("truncated opening submission")
            try:
                status, reason = _verify(encoded.decode("ascii"), raw, *item.statement, diagnose=diagnose)
            except (ValueError, TypeError, OverflowError) as exc:
                status, reason = "invalid", str(exc)[:240]
            verdict = status, reason, item.received, item.size
            result.append((idx, verdict, cpu + (time.process_time() - begin)))
        if proofs.read(1):
            raise ValueError("trailing opening bytes")
    path.unlink()
    return result


class Workers:
    """Persistent CPU pool. A check call serves one complete pick window."""

    def __init__(self, weights, workers=None):
        self.workers = _cpu_count() if workers is None else workers
        self._dir = tempfile.TemporaryDirectory(prefix="pouw-full-")
        self._pool = None
        self._raw = None
        self.roots = {}
        self._index = {}
        for descriptor, b in weights.items():
            _validate(b)
            if descriptor[1] in _DYNAMIC:
                raise ValueError("attention operands cannot be declared as static weights")
            i = len(self._index)
            self._index[descriptor] = i
            for suffix, plane in (("codes", b.codes), ("scales", b.scales)):
                path = Path(self._dir.name) / f"{i}-{suffix}.npy"
                np.save(path, np.ascontiguousarray(plane), allow_pickle=False)

    def prepare(self, key_raw):
        raw = bytes(key_raw)
        if len(raw) != 108:
            raise ValueError("expected a complete 108-byte weight key")
        if self._raw == raw:
            return
        if self._pool is not None:
            self._pool.shutdown()
        self._raw, self.roots = None, {}
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload([])
        self._pool = ProcessPoolExecutor(self.workers, mp_context=ctx, initializer=_initialize)
        jobs = [(self._dir.name, index, raw) for index in self._index.values()]
        jobs.extend([(self._dir.name, None, raw)] * max(0, self.workers - len(jobs)))
        values = [roots for roots in self._pool.map(_prepare, jobs) if roots is not None]
        self.roots = dict(zip(self._index, values, strict=True))
        self._raw = raw

    def _submit_first(self, operands, work, diagnose):
        with tempfile.TemporaryDirectory(dir=self._dir.name) as inbox:
            chunks = [
                (self._dir.name, self._raw, operands, work[start : start + 16], Path(inbox) / str(start))
                for start in range(0, len(work), 16)
            ]
            # No verification task can delay another group's submission.
            pending = list(self._pool.map(_submit_group, chunks))
            jobs = [(chunk[-1], self._raw, items, diagnose) for chunk, items in zip(chunks, pending, strict=True)]
            return list(self._pool.map(_verify_group, jobs))

    def check(self, key_raw, tasks, *, diagnose=False, submit_first=False):
        """With diagnostics on, the reason for policy and zero includes all failed checks and the raw report."""
        if diagnose:
            # Detect a missing upstream binding even if every sampled opening matches.
            try:
                from pouw.upstream import policy
            except ImportError as exc:
                raise RuntimeError("could not load the V4 policy diagnostic") from exc

            if not callable(policy.diagnose_jackpot_policy_v4):
                raise RuntimeError("missing V4 policy diagnostic")
        self.prepare(key_raw)
        items = list(tasks)
        results = [None] * len(items)
        self.cpu_seconds = [0.0] * len(items)
        refs, work = {}, []

        shared_file = tempfile.NamedTemporaryFile if submit_first else tempfile.TemporaryFile
        with shared_file(dir=self._dir.name) as shared:

            def store(matrix):
                ident = id(matrix)
                if ident not in refs:
                    _validate(matrix)
                    refs[ident] = (shared.tell(), *matrix.shape)
                    for data in (matrix.codes, matrix.scales):
                        shared.write(memoryview(np.ascontiguousarray(data)).cast("B"))
                return refs[ident]

            for i, (header, label, a, b, roots, row, col, digest) in enumerate(items):
                try:
                    static = self._index.get(label)
                    if (label[1] in _DYNAMIC) != (b is not None) or (b is None and static is None):
                        raise ValueError("incorrect operand source for picked label")
                    if len(header) != 76 or len(digest) != 32 or len(roots) != 128:
                        raise ValueError("incorrect header, digest or root lengths")
                    work.append(
                        (i, header, static, store(a), store(b) if b is not None else None, roots, row, col, digest)
                    )
                except (TypeError, ValueError) as exc:
                    results[i] = ("invalid", str(exc)[:240], time.time(), 0)
            shared.flush()
            # A group can reuse one opening's trees for adjacent picks.
            work.sort(key=lambda t: (-t[3][2], t[3][0]))
            if submit_first:
                groups = self._submit_first(shared.name, work, diagnose)
            else:
                chunks = [
                    (self._dir.name, self._raw, DupFd(shared.fileno()), work[start : start + 16], diagnose)
                    for start in range(0, len(work), 16)
                ]
                groups = self._pool.map(_open_group, chunks)
            for group in groups:
                for idx, result, cpu in group:
                    self.cpu_seconds[idx] = cpu
                    results[idx] = result
        if any(x is None for x in results):
            raise RuntimeError("missing CPU verdict")
        return results

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        self._dir.cleanup()
