"""CUDA event intervals grouped by scheduled step and model operation."""

from collections import Counter, defaultdict

import torch


class Timings:
    def __init__(self):
        self.pending = []
        self.free = []
        self.seconds = defaultdict(Counter)

    def start(self):
        event = self.free.pop() if self.free else torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def end(self, kind, name, start):
        self.pending.append((kind, name, start, self.start()))

    def flush(self):
        if not self.pending:
            return
        torch.cuda.synchronize()
        for kind, name, start, stop in self.pending:
            self.seconds[kind][name] += start.elapsed_time(stop) / 1000
            self.free.extend((start, stop))
        self.pending.clear()

    def report(self):
        self.flush()
        return {kind: dict(products) for kind, products in self.seconds.items()}
