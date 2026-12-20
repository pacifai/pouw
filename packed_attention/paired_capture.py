"""Paired long dense diagnostics. No committed work is claimed by the sampling pass."""

import hashlib
import json
import time
from collections import defaultdict
from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from blake3 import blake3
from miner_base.block_submission import PrebuiltCommitment
from miner_base.commitment import commit_planes
from miner_base.protocol import a_keys, commitment_keys, noise_seed_b

from pouw.upstream import CommittedProduct, EncodedMatrix, JobHeader

from . import request_ops
from .isolated import cpu_array
from .long_profile import Experiment
from .paired_plan import NK, select
from .request_cuda import extension
from .request_five import local_job
from .request_long import CACHE, GEN, ORDER, TAGS, Run

LABELS = dict(qkv="qkv_proj", o="o_proj", gate_up="gate_up_proj", down="down_proj")
CREDIT_LAYER = 15


def header_for(master, tag, slot):
    msg = b"pouw/isolated/v1" + master.raw + tag.to_bytes(4, "little") + slot.to_bytes(4, "little")
    return JobHeader(master.raw[:36] + blake3(msg).digest() + master.raw[68:])


def cpu_product(header, key, a, b, cached):
    ka, kb = commitment_keys(header.raw, key.raw)
    if cached is None:
        prod = CommittedProduct(header, (key,), a, b)
    else:
        prod = copy(cached)
        prod.header = header
        prod.shape = (a.shape[0], b.shape[0])
        prod._a = a.planes()
        prod._a_tree = PrebuiltCommitment(commit_planes(prod._a, ka, prod._config.a_hash_id), ka)
    cfg = prod._config
    seed = noise_seed_b(prod._b_tree.commitment.digest, kb, cfg.p_b(prod.shape[1]))
    got = a_keys(prod._a_tree.commitment.digest, seed, ka, cfg.p_a(len(a.codes))).jackpot_key
    return prod, bytes(got)


class Capture:
    def __init__(self, stock, log):
        self.arm = "stock" if stock else "custom"
        self.folder = CACHE / (self.arm + "-proofs")
        self.folder.mkdir(exist_ok=True)
        self.log = log
        self.stock = stock
        self.master = local_job().header
        self.key = local_job().listed_weights_keys()[0]
        self.seed = (CACHE / "audit_seed").read_text().strip()
        self.shadow = extension() if stock else None
        self.buffer = None
        self.schedule = hashlib.sha256()
        self.table = {}
        self.weights = {}
        self.count = 0
        self.t0 = time.monotonic()
        self.saved = set()
        self.bytes = 0

    def prepare(self, step, entries, enabled):
        self.step = step
        self.entries = entries
        self.schedule.update(json.dumps(entries).encode())
        self.by = defaultdict(list)
        if not enabled:
            return
        if step:
            self.log(
                dict(
                    event="capture_step", mode=self.arm, step=step, draws=self.count, elapsed=time.monotonic() - self.t0
                )
            )
        for draw in select(entries, step, self.seed):
            self.by[draw["layer"], draw["op"]].append(draw)
        if len(self.by) != 128:
            raise RuntimeError("unexpected draw count")
        self.raw_indices = [(req, pos + i) for req, pos, rows, _ in entries for i in range(rows)]

    def rerun_stock(self, args):
        # The stock kernel exposes winning records only. Observe the raw noised operands
        # with a separate all-digest kernel, without replacing the serving output.
        ax, by, key = args[0], args[1], args[6]
        if self.buffer is not None or ax.size(0) != 8192:
            raise RuntimeError("unexpected stock replay order")
        self.buffer = (ax, by, key)

    def mapped(self, j):
        layer, name = ORDER[j]
        op = LABELS[name]
        return layer, op, TAGS[layer, name], self.by[layer, op]

    def save_case(self, phase, op, a, b, request, token):
        file = self.folder / (phase + "-" + op + ".npz")
        if (phase, op) in self.saved or (request, token) != (0, 0 if phase == "prefill" else 8192):
            raise RuntimeError("wrong matched workload")
        if a.shape[0] != (128 if phase == "prefill" else 4) or (
            phase == "decode" and (not np.all(a.codes == a.codes[:1]) or not np.all(a.scales == a.scales[:1]))
        ):
            raise RuntimeError("incorrect replay shape")
        np.savez(file, ac=a.codes, asc=a.scales, bc=b.codes, bs=b.scales)
        self.saved.add((phase, op))
        self.log(
            dict(event="case", mode=self.arm, phase=phase, op=op, layer=CREDIT_LAYER, request=request, token=token)
        )

    def stock_call(self, j, state, held):
        from .stock_evidence import stock_operands

        layer, op, _, draws = self.mapped(j)
        if state.layer_name.split(".")[-1] != op or f".layers.{layer}." not in "." + state.layer_name:
            raise RuntimeError(f"wrong stock layer {j} {state.layer_name}")
        ac, asc, owner, b = stock_operands(state, held)
        a = EncodedMatrix(cpu_array(ac), cpu_array(asc))
        prod, check = self.commit(j, self.master, a, b, owner)
        if self.buffer is None:
            raise RuntimeError("stock GPU diagnostic absent")
        for d in draws:
            ax, by, key = self.buffer
            row, col = d["pearl_corner"]
            start = row // 64 * 64
            _, hashes = self.shadow.dense(ax[start : start + 64], by[col : col + 64], key.view(1, 32).repeat(16, 1))
            self.write(j, d, prod, hashes, check)
        self.buffer = None
        if layer == CREDIT_LAYER and self.step in (0, 1):
            if self.step == 0:
                if self.raw_indices[:128] != [(0, i) for i in range(128)]:
                    raise RuntimeError("incorrect first prompt")
                self.save_case("prefill", op, EncodedMatrix(a.codes[:128], a.scales[:128]), b, 0, 0)
            else:
                r = self.raw_indices.index((0, 8192))
                self.save_case(
                    "decode",
                    op,
                    EncodedMatrix(np.repeat(a.codes[r : r + 1], 4, 0), np.repeat(a.scales[r : r + 1], 4, 0)),
                    b,
                    0,
                    8192,
                )

    def custom_call(self, j, opt, record):
        layer, op, tag, draws = self.mapped(j)
        if j not in self.weights:
            w = opt.p.blocks[tag].prepared
            self.weights[j] = EncodedMatrix(cpu_array(w.codes), cpu_array(w.scales))
        b = self.weights[j]
        for d in draws:
            prompt = d["phase"] == "prefill"
            r = record if prompt else opt.graphs[j][-1]
            block = d["rotated_block"]
            a = EncodedMatrix(cpu_array(r.codes[block]), cpu_array(r.scales[block]))
            header = header_for(self.master, tag, d["child_slot"])
            prod, check = self.commit(j, header, a, b, r.owners[block])
            self.write(j, d, prod, r.hashes[block], check)
        if layer == CREDIT_LAYER and self.step in (0, 1):
            if self.step == 0:
                if self.raw_indices[:128] != [(0, i) for i in range(128)]:
                    raise RuntimeError("incorrect first prompt")
                r, phase, tok = record, "prefill", 0
            else:
                if [(i, s) for i, s, n, _ in self.entries if s >= 8192] != [(0, 8192)]:
                    raise RuntimeError("unexpected first mixed decode")
                r, phase, tok = opt.graphs[j][-1], "decode", 8192
            self.save_case(phase, op, EncodedMatrix(cpu_array(r.codes[0]), cpu_array(r.scales[0])), b, 0, tok)

    def commit(self, j, header, a, b, owner):
        n, k = NK[self.mapped(j)[1]]
        if (n, k) != b.shape or a.shape[1] != k:
            raise RuntimeError("wrong product")
        prod, predicted = cpu_product(header, self.key, a, b, self.table.get(j))
        if j not in self.table:
            saved = copy(prod)
            saved._a = saved._a_tree = None
            self.table[j] = saved
        return prod, predicted == cpu_array(owner).tobytes()

    def write(self, j, d, prod, grid, check):
        row, col = d["pearl_corner" if self.stock else "rotated_corner"]
        gpu = cpu_array(grid[(row % 64) // 4, 0] if self.stock else grid[row // 4, col // 64]).tobytes()
        if len(gpu) != 32:
            raise RuntimeError("incorrect GPU digest shape")
        proof = prod.proof(row, col).encode()
        rec = dict(draw=d, header=prod.header.raw.hex(), owner_ok=check, digest=gpu.hex(), proof=proof)
        with (self.folder / f"{j:03}.jsonl").open("w" if self.step == 0 else "a") as f:
            self.bytes += f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.count += 1


def experiment(base, stock, tokens, log, end):
    def shared_job():
        msg = local_job()
        key = msg.listed_weights_keys()[0]
        return SimpleNamespace(
            incomplete_header_bytes=msg.header.raw,
            parent_header=key.raw,
            target=msg.target.value if hasattr(msg.target, "value") else msg.target,
        ), (key, msg.header)

    with patch.object(request_ops, "diagnostic_job", shared_job):
        opt = None if stock else Experiment(base.model, log)
    if opt:
        opt.prepare_audit()
        opt.variant = "rotate"
        opt.overlap = True
    mode = "wait" if stock else "matched"
    Run(base, mode, opt, False).generate(tokens[:3], 5)
    run = Run(base, mode, opt, True)
    cap = Capture(stock, log)
    run.capture = cap
    if opt:
        opt.capture = cap
    log(dict(event="capture_start", mode=cap.arm, header=cap.master.raw.hex(), seed=cap.seed))
    r = run.generate(tokens, GEN)
    if (
        r["projection_calls"] != 3072
        or r["declined"]
        or r["coverage"]["decode"]["covered"] != 254 * 6979321856
        or r["coverage"]["prefill"]["covered"] != 196354 * 6979321856
        or len(cap.saved) != 8
        or cap.count != 6016
    ):
        raise RuntimeError("incomplete capture")
    log(
        dict(
            event="paired_capture",
            mode=cap.arm,
            schedule=cap.schedule.hexdigest(),
            bytes=cap.bytes,
            draws=cap.count,
            **r,
        )
    )
