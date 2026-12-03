"""Jobs, and the issuer that hands them out.

A job carries the verifier's fresh random value, which seeds the noise of
every multiplication, so work done under a job can't have been done before
the job was issued.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

from ..upstream import PROOF_FORMAT_VERSION, JobHeader, JobMessage, Target

KEEP_MAX_AGES = 4
MAX_GPU_ID_LEN = 128
# Bounds the jobs a flood of made-up GPU IDs can make the verifier keep, and hash the weights for.
MAX_GPU_IDS = 256


@dataclass(frozen=True)
class Job:
    header: JobHeader
    target: Target
    issued_at: float
    proof_format_version: int = PROOF_FORMAT_VERSION
    gpu_id: str | None = None

    @property
    def job_id(self) -> str:
        return self.header.random_value.hex()[:12]

    def message(self) -> JobMessage:
        return JobMessage(self.header, self.target.value, self.proof_format_version)


class JobIssuer:
    """Hands out a new job every interval_s for each GPU ID, and looks up the jobs it issued.

    The ID None stands for the shared job, used when attribution is off or a prover sends no ID.

    The issuer forgets a job, and the verifier its tiles, keep_s after issuing
    it. Every proof under that job is already stale by then, so forgetting it
    changes only the rejection, from on_time to issued_job, and bounds the
    verifier's memory. The maximum age, not forgetting, is what rejects slow
    proofs.
    """

    def __init__(
        self,
        target: Target,
        interval_s: float,
        max_age_s: float,
        on_new_job: Callable[[Job], None] | None = None,
        forget_old: bool = True,
        max_gpu_ids: int = MAX_GPU_IDS,
    ):
        self.target = target
        self.interval_s = interval_s
        self.max_age_s = max_age_s
        self.on_new_job = on_new_job
        self.forget_old = forget_old
        self.max_gpu_ids = max_gpu_ids
        self.on_forget: Callable[[list[bytes]], None] | None = None
        self._issued: dict[bytes, Job] = {}
        self._current: dict[str | None, Job] = {}
        self._lock = threading.Lock()

    @property
    def keep_s(self) -> float:
        """How long the issuer remembers a job: well past the maximum age, after which no proof under it can pass."""
        return KEEP_MAX_AGES * self.max_age_s

    def current(self, now: float | None = None, gpu_id: str | None = None) -> Job:
        """The GPU's current job, issued now if it has none, it's older than interval_s, or the clock ran backward.

        Raises ValueError for a new GPU ID when max_gpu_ids IDs already hold live jobs.
        """
        now = time.time() if now is None else now
        forgotten: list[bytes] = []
        try:
            with self._lock:
                job = self._current.get(gpu_id)
                if job is None or not 0 <= now - job.issued_at < self.interval_s:
                    if self.forget_old:
                        forgotten = self._forget_before(now - self.keep_s)
                    if gpu_id is not None and gpu_id not in self._current and self._gpu_ids() >= self.max_gpu_ids:
                        raise ValueError(f"too many GPU IDs: at most {self.max_gpu_ids} may hold live jobs")
                    job = Job(JobHeader.new(self.target.bits, now, gpu_id), self.target, now, gpu_id=gpu_id)
                    self._current[gpu_id] = job
                    self._issued[job.header.raw] = job
                    if self.on_new_job is not None:
                        self.on_new_job(job)
                return job
        finally:
            if forgotten and self.on_forget is not None:
                self.on_forget(forgotten)

    def remember(self, job: Job) -> None:
        with self._lock:
            self._issued[job.header.raw] = job

    def lookup(self, header: JobHeader) -> Job | None:
        with self._lock:
            return self._issued.get(header.raw)

    def _gpu_ids(self) -> int:
        return len(self._current) - (None in self._current)

    def _forget_before(self, cutoff: float) -> list[bytes]:
        """Drops the jobs issued before cutoff, and returns their headers."""
        forgotten = [h for h, j in self._issued.items() if j.issued_at < cutoff]
        for h in forgotten:
            del self._issued[h]
        self._current = {g: j for g, j in self._current.items() if j.issued_at >= cutoff}
        return forgotten
