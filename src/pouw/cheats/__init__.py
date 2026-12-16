"""Cheats on real proofs: each takes an honest submission and returns a cheated submission.

The relay in pouw.cheats.relay sends them between the prover and the verifier,
so recorded runs show which check catches each one.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open

from ..json_rpc import RpcClient
from ..prover.cpu_prover import random_activations, search
from ..setup.protocol_settings import MAX_JOB_AGE_S
from ..upstream import GPU_FORMAT, EncodedMatrix, GpuType, JobMessage, PluginCall, Proof, ProofFormat, Target

FORGED_CODE_INDEX = 100
OTHER_GPU_ID = "GPU-B (relay)"
EASIER_FACTOR = 100_000
# A new job is at most one 5 s interval old, so a proof found within this
# budget still arrives before the 15 s maximum age.
SEARCH_S = 6.0
SEARCH_ROWS = 256


@dataclass
class Change:
    field: str
    original: str
    submitted: str


@dataclass
class Context:
    verifier: RpcClient
    job_seen_at: float
    # The job request params the prover sent for the honest proof's job.
    job_params: dict | None = None


class Skipped(Exception):
    """The cheat doesn't apply to this submission, for the reason in the message."""


class Cheat:
    key: str
    description: str
    # The cheated copy is byte for byte the honest submission, so only its second arrival is the cheat.
    resends_unchanged = False

    def apply(self, submission: dict, ctx: Context) -> tuple[dict, list[Change]]:
        raise NotImplementedError


class Replay(Cheat):
    key = "replay"
    description = "Sends the same proof again"
    resends_unchanged = True

    def apply(self, submission, ctx):
        return submission, [Change("submitted", "once", "again, unchanged")]


class ProvenCheat(Cheat):
    """A cheat the relay proves itself: a tile of a declared matrix, under the prover's current job.

    The CPU prover tries tiles until one fits the cheat or search_s passes, so
    the proof is genuine except for what the cheat changes.
    """

    def __init__(self, matrix: EncodedMatrix | None = None, search_s: float = SEARCH_S):
        self.matrix = matrix
        self.search_s = search_s

    def prove(self, ctx: Context, wanted, format: ProofFormat = GPU_FORMAT) -> tuple[dict, list[Change], dict]:
        """A submission whose proof satisfies wanted(proof, header, job), the search's change line, and the job."""
        if self.matrix is None:
            raise Skipped("no declared matrix to prove with: the relay needs --weights")
        job = ctx.verifier.call(PluginCall.GET_JOB, ctx.job_params)
        message = JobMessage.from_dict(job)
        header, keys = message.header, message.listed_weights_keys()
        A = random_activations(SEARCH_ROWS, self.matrix.shape[1])
        started = time.monotonic()
        proof, tried = search(
            header,
            keys,
            A,
            self.matrix,
            lambda p: wanted(p, header, job),
            deadline=started + self.search_s,
            format=format,
        )
        if proof is None:
            raise Skipped(f"no tile fit the cheat in {tried} tiles and {self.search_s:.0f} s")
        searched = Change(
            "search", "a winning tile from the GPU", f"{tried} tiles in {time.monotonic() - started:.1f} s"
        )
        return {"plain_proof": proof.encode(), "mining_job": job}, [searched], job


class EasierTarget(ProvenCheat):
    """Sends a tile that wins against a target `factor` times easier than the job's, but not against the job's own."""

    key = "difficulty"
    description = f"Sends a tile that wins only against a target {EASIER_FACTOR:,} times easier than the job's"

    def __init__(self, matrix: EncodedMatrix | None = None, factor: int = EASIER_FACTOR, search_s: float = SEARCH_S):
        super().__init__(matrix, search_s)
        self.factor = factor

    def apply(self, submission, ctx):
        def wins_only_easier(proof: Proof, header, job: dict) -> bool:
            easier = Target(job["target"]).easier(self.factor)
            return proof.wins(header, easier.bits)[0] and not proof.wins(header)[0]

        cheated, changes, job = self.prove(ctx, wins_only_easier)
        easier = Target(job["target"]).easier(self.factor)
        target = Change(
            "target the tile wins", f"{job['target']:.3e}", f"{easier.value:.3e} ({self.factor:,} times easier)"
        )
        return cheated, [target, *changes]


class OtherGpuType(ProvenCheat):
    """Sends a winning tile computed with another GPU type's arithmetic, which upstream's verify accepts as such."""

    key = "gpu_type"
    description = f"Sends a winning tile computed as a {GpuType.B200} computes it"
    format = ProofFormat(**{**vars(GPU_FORMAT), "gpu_type": GpuType.B200})

    def apply(self, submission, ctx):
        cheated, changes, _ = self.prove(ctx, lambda proof, header, job: proof.wins(header)[0], self.format)
        return cheated, [Change("GPU type", GPU_FORMAT.gpu_type, self.format.gpu_type), *changes]


class EditedTarget(Cheat):
    key = "edited_target"
    description = "Rewrites the target sent back with the proof to one 256 times easier"
    factor = 256

    def apply(self, submission, ctx):
        job = submission["mining_job"]
        easier = {**job, "target": job["target"] * self.factor}
        change = Change("job target", f"{job['target']:.3e}", f"{easier['target']:.3e} ({self.factor} times easier)")
        return {**submission, "mining_job": easier}, [change]


class ForgedActivation(Cheat):
    key = "forged"
    description = "Changes one activation's 8-bit code in the proof by one"

    def apply(self, submission, ctx):
        raw = bytearray(base64.b64decode(submission["plain_proof"]))
        at = Proof.a_leaf_offset(raw) + FORGED_CODE_INDEX
        before = _int8(raw[at])
        raw[at] = (raw[at] + 1) % 256
        change = Change("activation code in the first opened leaf of A", str(before), str(_int8(raw[at])))
        return {**submission, "plain_proof": base64.b64encode(bytes(raw)).decode("ascii")}, [change]


class OtherGpuJob(Cheat):
    key = "theft"
    description = "Submits the proof under a job issued to another GPU ID"

    def __init__(self, other_gpu_id: str = OTHER_GPU_ID):
        self.other_gpu_id = other_gpu_id

    def apply(self, submission, ctx):
        own = ctx.verifier.call(PluginCall.GET_JOB, ctx.job_params)
        other = ctx.verifier.call(PluginCall.GET_JOB, {"gpu_id": self.other_gpu_id})
        if other in (own, ctx.verifier.call(PluginCall.GET_JOB, ctx.job_params)):
            raise Skipped("the verifier returned a job for the prover's own GPU ID, so GPU attribution is off")
        change = Change("job", "the prover's job", f"{self.other_gpu_id}'s job")
        return {**submission, "mining_job": other}, [change]


class LateSubmission(Cheat):
    key = "precompute"
    description = "Holds the proof until its job is one second past the maximum age"
    resends_unchanged = True
    margin_s = 1.0

    def __init__(self, max_age_s: float = MAX_JOB_AGE_S):
        self.max_age_s = max_age_s

    def apply(self, submission, ctx):
        send_at = ctx.job_seen_at + self.max_age_s + self.margin_s
        time.sleep(max(0.0, send_at - time.time()))
        delay = f"{self.max_age_s + self.margin_s:.0f} s after the job was issued"
        return submission, [Change("submitted", "right after the win", delay)]


def _int8(byte: int) -> int:
    return byte - 256 if byte > 127 else byte


def load_matrix(paths: list[Path], name: str) -> EncodedMatrix:
    """One weight matrix from a checkpoint's safetensors files, by its name in the checkpoint."""
    for path in paths:
        with safe_open(str(path), framework="pt") as f:
            if name in f.keys():
                return EncodedMatrix.encode(f.get_tensor(name))
    raise ValueError(f"no tensor named {name} in {', '.join(map(str, paths))}")


def all_cheats(
    max_age_s: float = MAX_JOB_AGE_S,
    other_gpu_id: str = OTHER_GPU_ID,
    matrix: EncodedMatrix | None = None,
    easier_factor: int = EASIER_FACTOR,
) -> list[Cheat]:
    return [
        Replay(),
        EasierTarget(matrix, easier_factor),
        OtherGpuType(matrix),
        ForgedActivation(),
        OtherGpuJob(other_gpu_id),
        LateSubmission(max_age_s),
        EditedTarget(),
    ]


CHEATS = {cheat.key: cheat.description for cheat in all_cheats()}
