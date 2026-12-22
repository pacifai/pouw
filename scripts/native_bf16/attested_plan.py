"""Offline schedule and logical MAC denominator for the Llama 3.1 8B fixtures.

An entry is (request index, first input position, row count, 128-row block serial).
Checking the scheduler stream alone says nothing about which kernels ran.
"""

import hashlib
import json

SHORT_BATCHES = (1, 2, 4, 8, 16)
LONG = (24, 8192, 1024)
LAYERS = 32
WIDTH = 4096
VOCAB = 128256
DENSE = {"qkv": 6144, "o": WIDTH, "gate_up": 28672, "down": 14336}


def _schedule(batch, prompt, predictions, budget):
    positions = [0] * batch
    serials = [0] * batch
    stop = prompt + predictions - 1
    while min(positions) < stop:
        remaining = budget
        entries = []
        for req, start in enumerate(positions):
            if start == stop:
                continue
            rows = min(prompt - start, remaining) if start < prompt else 1
            entries.append((req, start, rows, serials[req]))
            positions[req] += rows
            serials[req] += (rows + 127) // 128
            remaining -= rows
            if not remaining:
                break
        yield tuple(entries)


def _macs(batch, prompt, predictions):
    result = {}
    # The first prediction uses the last prompt row. Decode starts at position prompt.
    for phase, start, rows, heads in (("prefill", 0, prompt, 1), ("decode", prompt, predictions - 1, predictions - 1)):
        for name, size in DENSE.items():
            result[f"{phase}/{name}"] = batch * LAYERS * rows * WIDTH * size
        # Each row t sees t+1 keys. Exclude causal masking and all physical padding.
        pairs = rows * (2 * start + rows + 1) // 2
        for name in ("qk", "pv"):
            result[f"{phase}/{name}"] = batch * LAYERS * pairs * WIDTH
        result[f"{phase}/head"] = batch * heads * WIDTH * VOCAB
    return result


class Plan:
    """One ordered run. Supply a step only after its execution has completed."""

    def __init__(self, batch, prompt, predictions):
        shape = batch, prompt, predictions
        if any(type(x) is not int for x in shape):
            raise ValueError("expected integer workload dimensions")
        if shape == LONG:
            budget = prompt
        elif batch in SHORT_BATCHES and (prompt, predictions) == (128, 9):
            budget = batch * prompt
        else:
            raise ValueError("unsupported workload")
        self.steps = tuple(_schedule(*shape, budget))
        # Preserve the original long benchmark's concatenated JSON representation.
        digest = hashlib.sha256()
        for step in self.steps:
            digest.update(json.dumps(step).encode())
        self.schedule_sha256 = digest.hexdigest()
        self.expected = _macs(*shape)
        self.completed = 0
        self._failed = False

    def complete(self, index, entries):
        if self._failed:
            raise ValueError("schedule already failed")
        self._failed = True
        if type(index) is not int or index != self.completed or index >= len(self.steps):
            raise ValueError("missing, duplicate or excess step")
        if not isinstance(entries, (tuple, list)) or any(
            not isinstance(row, (tuple, list)) or len(row) != 4 or any(type(x) is not int for x in row)
            for row in entries
        ):
            raise ValueError("malformed schedule entries")
        if tuple(map(tuple, entries)) != self.steps[index]:
            raise ValueError(f"unexpected schedule at step {index}")
        self.completed += 1
        self._failed = False

    def finish(self):
        if self._failed or self.completed != len(self.steps):
            self._failed = True
            raise ValueError("incomplete or failed schedule")
        return self.expected.copy()
