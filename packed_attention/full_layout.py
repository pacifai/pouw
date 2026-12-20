"""Verifier-owned inventory for a single synchronous Llama schedule.

The verifier accepts a complete stream of ordered digest grids, not just a
root provided by the prover. All draw positions are in units of live MACs.
"""

import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate

from blake3 import blake3

DENSE = {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (28672, 4096), "down": (4096, 14336)}
HEADS = tuple(range(0, 128256, 16384))
DYNAMIC = ("qk", "pv")
PICKS = 4414
DOMAIN = b"pouw/experimental/long-live/v1/"
FULL_SCHEDULE = "3ad6de5d57fad61d71741f3ce129a939fec9c7721c2fe0815dd83142d6a47c5f"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def encode(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False).encode()


def schedule(batch, length, outputs):
    pos = [0] * batch
    serial = [0] * batch
    while min(pos) < length + outputs - 1:
        left, entries = length, []
        for r, s in enumerate(pos):
            if s == length + outputs - 1:
                continue
            n = min(left, length - s) if s < length else 1
            entries.append((r, s, n, serial[r]))
            serial[r] += (n + 127) // 128
            pos[r] += n
            left -= n
            if not left:
                break
        yield tuple(entries)


def required(batch, length, outputs):
    result = Counter()
    for phase, tokens, head, last in (
        ("prefill", length, 1, length),
        ("decode", outputs - 1, outputs - 1, length + outputs - 1),
    ):
        for name, (n, k) in DENSE.items():
            result[phase + "/" + name] = batch * 32 * tokens * n * k
        pairs = tokens * (2 * last - tokens + 1) // 2
        for name in DYNAMIC:
            result[phase + "/" + name] = batch * 32 * 4096 * pairs
        result[phase + "/head"] = batch * head * 4096 * 128256
    return result


def inventory(entries, length):
    dense = []
    att = []
    heads = []
    for req, pos, n, _ in entries:
        end = pos + n
        for x in range(pos, end, 128):
            dense.append((req, x, min(128, end - x), 0, 1))
        x = pos
        while x < end:
            high = min(end, (x // 128 + 1) * 128)
            att.append((req, x, high - x, 0, (high + 127) // 128))
            x = high
        if end >= length:
            heads.append((req, end - 1, 1, 0, 1))
    return tuple(dense), tuple(att), tuple(heads)


class Manifest:
    def __init__(self, batch, length, outputs):
        self.length = length
        self.batch = batch
        self.plan = list(schedule(batch, length, outputs))
        self.expected = required(batch, length, outputs)
        self.seen = Counter()
        h = hashlib.sha256()
        for e in self.plan:
            h.update(json.dumps(e).encode())
        self.schedule = h.hexdigest()
        if (batch, length, outputs) == (24, 8192, 1024):
            require(self.schedule == FULL_SCHEDULE, "unexpected schedule")
        self.index = -1
        self.layer = -1
        self.pending = {}
        self.closed = True
        self.products = 0

    def start(self, index, entries):
        require(self.closed and index == self.index + 1 and index < len(self.plan), "step discontinuity")
        require(tuple(map(tuple, entries)) == self.plan[index], "unexpected schedule or slot reuse")
        self.index, self.layer, self.closed = index, -1, False
        dense, att, heads = inventory(entries, self.length)
        self.body = {**{k: dense for k in DENSE}, **{k: att for k in DYNAMIC}}
        self.heads = {(i, "head"): set(heads) for i in HEADS}

    def next_layer(self, step, i):
        require(not self.closed and step == self.index and i == self.layer + 1 and i < 32, "layer discontinuity")
        require(not self.pending, "missing products before next layer")
        self.layer = i
        self.pending = {(i, k): set(v) for k, v in self.body.items()}

    def take(self, i, name, coords, padded):
        coords = tuple(map(tuple, coords))
        require(not self.closed and coords, "empty or unplanned product")
        if name == "head":
            require(self.layer == 31 and not self.pending, "head before last layer")
            table = self.heads
        else:
            table = self.pending
        key = (i, name)
        require(key in table, "unplanned layer or operation")
        for group in coords:
            require(group in table[key], f"unexpected or duplicate {key} at {group}")
            table[key].remove(group)
        if not table[key]:
            del table[key]
        b = Batch(self.index, i, name, coords, self.length)
        require(b.size <= padded, "product dropped during padding")
        self.seen.update(b.work)
        self.products += b.size
        return b

    def end(self, index):
        require(not self.closed and self.index == index and self.layer == 31, "incomplete step")
        require(not self.pending and not self.heads, "missing head or dense/attention group")
        self.closed = True

    def finish(self):
        require(self.closed and self.index + 1 == len(self.plan) and self.seen == self.expected, "incomplete workload")


@dataclass
class Batch:
    step: int
    layer: int
    name: str
    coords: tuple
    length: int

    def __post_init__(self):
        self.dynamic = self.name in DYNAMIC
        head = self.name == "head"
        if self.dynamic:
            self.n, self.k = 128, 1024
        elif head:
            self.n, self.k = min(16384, 128256 - self.layer), 4096
        else:
            self.n, self.k = DENSE[self.name]
        self.m = 4 if head or self.coords[0][1] >= self.length else (512 if self.dynamic else 128)
        weights = []
        self.work = Counter()
        self.types = []
        self.bases = []
        self.size = 0
        for _, pos, count, first, banks in self.coords:
            require(head or ((pos >= self.length) == (self.m == 4)), "mixed product geometry")
            require(first == 0, "unexpected bank offset")
            self.bases.append(self.size)
            self.size += banks
            tag = ("prefill/" if pos < self.length else "decode/") + self.name
            macs = count * (2 * pos + count + 1) // 2 * 4096 if self.dynamic else count * self.n * self.k
            self.work[tag] += macs
            self.types.append(tag)
            weights.append(macs)
        self.ends = list(accumulate(weights))
        self.total = self.ends[-1]
        self.payload = encode([self.step, self.layer, self.name, self.coords, self.m, self.n, self.k])
        self.grid = (self.size, self.m // 4, self.n // 64, 32)

    def pick(self, mac):
        require(0 <= mac < self.total, "bad draw")
        j = bisect_right(self.ends, mac)
        mac -= self.ends[j - 1] if j else 0
        _, pos, count, _, banks = self.coords[j]
        if not self.dynamic:
            row, offset = divmod(mac, self.n * self.k)
            return (self.bases[j], row // 4 * 4, offset // self.k // 64 * 64), self.types[j]
        # Position t has pos+t+1 visible keys. Each live pair costs 4,096 MACs.
        pair, component = divmod(mac, 4096)
        t = (math.isqrt((2 * pos + 1) ** 2 + 8 * pair) - (2 * pos + 1)) // 2
        key = pair - t * (2 * pos + t + 1) // 2
        require(0 <= t < count and 0 <= key <= pos + t and key // 128 < banks, "causal index")
        # QK output columns index time. PV output columns index head features.
        col = key % 128 if self.name == "qk" else component % 128
        return (self.bases[j] + key // 128, t * 4, col // 64 * 64), self.types[j]


def child_prefix(raw, batch):
    return blake3(DOMAIN + b"child" + raw + batch.payload).digest(length=24)


def child(raw, prefix, i):
    return raw[:36] + prefix + i.to_bytes(8, "little") + raw[68:]


def draw(root, ends):
    require(len(root) == 32 and ends and ends[-1] > 0, "bad commitment")
    data = blake3(DOMAIN + b"picks" + root).digest(length=16 * PICKS)
    for j in range(0, len(data), 16):
        pos = int.from_bytes(data[j : j + 16], "little") % ends[-1]
        group = bisect_right(ends, pos)
        yield group, pos - (ends[group - 1] if group else 0)
