"""The session file: recorded runs, every proof checked again, in the one file the demo site reads.

Each run directory comes from scripts/run_e2e.sh with RECORD=1. It holds
run.json, recording.jsonl, and serving_since, and may hold cheats.jsonl from
the relay and gemm_shapes.jsonl from patches/0003. Times in the session file
are seconds since vLLM started serving, so vLLM's warm-up proofs have negative
times.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..cheats.proof_cheats import CHEATS
from ..cheats.relay import submission_hash
from ..setup.declared_weights import DeclaredWeights
from ..upstream import GPU_FORMAT
from ..verifier.checks import CHECKS, Verdict
from .recorder import Recording, load, replay

FORMAT = "pouw.session.v2"
CHANGED_MODEL = "changed_model"
CHANGED_MODEL_DESCRIPTION = "Serves a copy of the declared model with one weight changed in every declared matrix"
# run.json fields that scripts/run_e2e.sh always writes.
RUN_FIELDS = ("description", "model", "declared_model", "changed_model")
# run.json fields for the code and model a run used, null when the pod couldn't tell.
VERSION_FIELDS = ("pouw_commit", "upstream_commit", "patches_sha256", "declared_model_revision")
TIME_DECIMALS = 3
# How long the demo's timeline runs past a run's last proof.
TIMELINE_TAIL_S = 5.0


def write(run_dirs: list[Path], out: Path, gpu: str | None, weights: list[Path] | None = None) -> dict:
    session = build(run_dirs, gpu, weights)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(session, separators=(",", ":")))
    return session


def build(run_dirs: list[Path], gpu: str | None, weights: list[Path] | None = None) -> dict:
    declared: dict[tuple[str, int], DeclaredWeights] = {}
    runs = []
    for run_dir in run_dirs:
        meta = run_meta(run_dir)
        recording = load(run_dir / "recording.jsonl")
        model = meta["declared_model"], recording.settings["tensor_parallel"]
        if model not in declared:
            files = weights or sorted(Path(model[0]).glob("*.safetensors"))
            declared[model] = DeclaredWeights.from_safetensors(files, tensor_parallel=model[1])
            if not declared[model].matrices:
                source = (
                    "the --weights files" if weights else f"{model[0]}, the declared model in {run_dir / 'run.json'}"
                )
                raise ValueError(f"no bf16 layer weights in {source}; pass the declared model's files with --weights")
        runs.append(build_run(run_dir, recording, declared[model]))
    return {
        "format": FORMAT,
        "recorded_utc": min(run["started_utc"] for run in runs) if runs else None,
        "gpu": gpu,
        "proof_format": {
            "gpu_type": GPU_FORMAT.gpu_type,
            "tile": [GPU_FORMAT.tile.rows, GPU_FORMAT.tile.cols],
            "noise_rank": GPU_FORMAT.noise_rank,
        },
        "checks": CHECKS,
        "cheats": {**CHEATS, CHANGED_MODEL: CHANGED_MODEL_DESCRIPTION},
        "runs": runs,
    }


def build_run(run_dir: Path, recording: Recording, weights: DeclaredWeights) -> dict:
    meta = run_meta(run_dir)
    serving_since = float((run_dir / "serving_since").read_text())
    proofs = _check_again(run_dir, recording, weights, serving_since, meta["changed_model"])
    settings = recording.settings
    work = GemmWork.read(run_dir / "gemm_shapes.jsonl", serving_since)
    return {
        "name": run_dir.name,
        "description": meta["description"],
        "model": meta["model"],
        "declared_model": meta["declared_model"],
        "changed_model": meta["changed_model"],
        "versions": {key: meta.get(key) for key in VERSION_FIELDS},
        "started_utc": _utc(recording.started_at()),
        "settings": {
            key: settings.get(key) for key in ("win_probability", "interval_s", "max_age_s", "tensor_parallel")
        },
        "duration_s": round(max((p["t"] for p in proofs), default=0) + TIMELINE_TAIL_S, 1),
        "noisy_share": work and work.noisy_share(),
        "proven_share": work and work.proven_share(proofs),
        "proofs": proofs,
    }


def _check_again(run_dir, recording, weights, serving_since: float, changed_model: bool) -> list[dict]:
    cheats = CheatLabels(run_dir / "cheats.jsonl")
    proofs = []
    for (arrival, submission), verdict in zip(recording.submissions, replay(recording, weights)):
        mark = cheats.label(submission)
        cheat = CHANGED_MODEL if changed_model else mark and mark["cheat"]
        proofs.append(_proof(round(arrival - serving_since, TIME_DECIMALS), verdict, cheat, mark))
    return proofs


def _proof(t: float, v: Verdict, cheat: str | None, mark: dict | None) -> dict:
    return {
        "t": t,
        "accepted": v.accepted,
        "check": v.check,
        "reason": v.reason,
        "cheat": cheat,
        "changes": mark["changes"] if mark else [],
        "weight": v.weight,
        "m": v.m,
        "n": v.n,
        "k": v.k,
        "row": v.row,
        "col": v.col,
        "gpu_id": v.gpu_id,
        "work": round(v.work),
    }


class CheatLabels:
    """The relay's log, keyed by submission. A cheat that resends a proof unchanged marks only its second arrival."""

    def __init__(self, path: Path):
        lines = path.read_text().splitlines() if path.exists() else []
        self._marks = {m["hash"]: m for m in map(json.loads, filter(str.strip, lines)) if "hash" in m}
        self._seen: set[str] = set()

    def label(self, submission: dict) -> dict | None:
        h = submission_hash(submission)
        mark = self._marks.get(h)
        first_arrival = h not in self._seen
        self._seen.add(h)
        if mark and mark["repeat"] and first_arrival:
            return None
        return mark


@dataclass
class GemmWork:
    """Linear layers' multiply-adds after serving started, from patches/0003's log of every linear call."""

    total: int
    noisy: int

    @classmethod
    def read(cls, shapes: Path, since: float) -> GemmWork | None:
        if not shapes.exists():
            return None
        work = cls(0, 0)
        for line in filter(str.strip, shapes.read_text().splitlines()):
            gemm = json.loads(line)
            if gemm["time"] >= since:
                macs = gemm["m"] * gemm["n"] * gemm["k"]
                work.total += macs
                work.noisy += macs if gemm["outcome"] == "noisy" else 0
        return work if work.total else None

    def noisy_share(self) -> float:
        """Share of the multiply-adds that ran the noisy multiply, as the prover logged it."""
        return self.noisy / self.total

    def proven_share(self, proofs: list[dict]) -> float:
        """Share of the multiply-adds that accepted proofs stand for.

        Each accepted proof's work is an estimate: a tile's multiply-adds
        divided by its chance to win. The sum is a statistical estimate whose
        relative spread is about one over the square root of the number of
        accepted proofs.
        """
        return sum(p["work"] for p in proofs if p["accepted"] and p["t"] >= 0) / self.total


def run_meta(run_dir: Path) -> dict:
    path = run_dir / "run.json"
    meta = json.loads(path.read_text())
    missing = [key for key in RUN_FIELDS if key not in meta]
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}; scripts/run_e2e.sh writes them")
    return meta


def _utc(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
