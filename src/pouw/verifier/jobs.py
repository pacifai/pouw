"""Jobs, and the issuer that hands them out.

A job carries the verifier's fresh random value, which seeds the activation
side's noise and every tile's hash, so work done under a job can't have been
done before the job was issued. It also lists the weights keys a proof may
use, which seed the weight side's noise. The issuer replaces the newest key
far less often than it issues jobs, so the prover prepares its weights once
for many jobs.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Callable

from ..upstream import (
    PROOF_FORMAT_VERSION,
    WEIGHTS_KEYS_PER_JOB,
    JobHeader,
    JobMessage,
    RandomBytes,
    WeightsKey,
)

KEEP_MAX_AGES = 4


@dataclass(frozen=True)
class Job:
    header: JobHeader
    issued_at: float
    # Newest first. The header names the newest.
    weights_keys: tuple[WeightsKey, ...]
    proof_format_version: int = PROOF_FORMAT_VERSION

    @property
    def job_id(self) -> str:
        return self.header.random_value.hex()[:12]

    def message(self) -> JobMessage:
        return JobMessage.issued(self.header, self.proof_format_version, self.weights_keys)


class JobIssuer:
    """Hands out a new job every interval_s, and looks up the jobs it issued.

    A weights key is listed for WEIGHTS_KEYS_PER_JOB intervals of
    weights_key_interval_s, and a new one starts every interval.

    The issuer forgets a job, and the verifier its tiles, keep_s after issuing
    it. Every proof under that job is already stale by then, so forgetting it
    changes only the rejection, from on_time to issued_job, and bounds the
    verifier's memory. The maximum age, not forgetting, is what rejects slow
    proofs.
    """

    def __init__(
        self,
        interval_s: float,
        max_age_s: float,
        weights_key_interval_s: float,
        random_bytes: RandomBytes = os.urandom,
    ):
        self.interval_s = interval_s
        self.max_age_s = max_age_s
        self.weights_key_interval_s = weights_key_interval_s
        self.random_bytes = random_bytes
        self.on_forget: Callable[[list[bytes]], None] | None = None
        self._issued: dict[bytes, Job] = {}
        self._current: Job | None = None
        self._weights_keys: tuple[WeightsKey, ...] = ()
        self._lock = threading.Lock()

    @property
    def keep_s(self) -> float:
        """How long the issuer remembers a job: well past the maximum age, after which no proof under it can pass."""
        return KEEP_MAX_AGES * self.max_age_s

    def current(self, now: float | None = None) -> Job:
        """The current job, issued now if there is none, it's older than interval_s, or the clock ran backward."""
        now = time.time() if now is None else now
        forgotten: list[bytes] = []
        with self._lock:
            job = self._current
            if job is None or not 0 <= now - job.issued_at < self.interval_s:
                forgotten = self._forget_before(now - self.keep_s)
                keys = self._weights_keys_at(now)
                job = self._current = Job(JobHeader.new(keys[0], now, self.random_bytes), now, keys)
                self._issued[job.header.raw] = job
        if forgotten and self.on_forget is not None:
            self.on_forget(forgotten)
        return job

    def remember(self, job: Job) -> None:
        with self._lock:
            self._issued[job.header.raw] = job

    def lookup(self, header: JobHeader) -> Job | None:
        with self._lock:
            return self._issued.get(header.raw)

    def _weights_keys_at(self, now: float) -> tuple[WeightsKey, ...]:
        """The weights keys of a job issued now.

        Adds a key if the newest is weights_key_interval_s old, and drops the
        ones older than WEIGHTS_KEYS_PER_JOB intervals, however long nobody
        asked for a job.
        """
        keys = self._weights_keys
        if not keys or not 0 <= now - keys[0].issued_at < self.weights_key_interval_s:
            keys = (WeightsKey.new(keys[0] if keys else None, now, self.random_bytes), *keys)
        lifetime_s = WEIGHTS_KEYS_PER_JOB * self.weights_key_interval_s
        self._weights_keys = tuple(key for key in keys if 0 <= now - key.issued_at < lifetime_s)
        return self._weights_keys

    def _forget_before(self, cutoff: float) -> list[bytes]:
        """Drops the jobs issued before cutoff, and returns their headers."""
        forgotten = [h for h, j in self._issued.items() if j.issued_at < cutoff]
        for h in forgotten:
            del self._issued[h]
        return forgotten
