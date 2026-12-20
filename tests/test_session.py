"""Recorded runs become a session file: the relay's cheats fail the expected checks and are marked."""

import base64
import json
import time

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pouw.cheats.proof_cheats import CHEATS, Context, EasierTarget, OtherGpuJob, OtherGpuType, Skipped, all_cheats
from pouw.cheats.relay import Relay
from pouw.cli import main
from pouw.json_rpc import RpcClient, stop_server
from pouw.prover.cpu_prover import prove, random_activations
from pouw.record.recorder import Recorder
from pouw.record.session import FORMAT, GemmWork, build
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import EncodedMatrix, JobHeader, JobMessage, PluginCall, Proof, Target
from pouw.verifier.checks import Verifier
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.service import VerifierService

K = 1024
M = 128
WIN = 1 / 8
NAME = "model.layers.0.self_attn.o_proj.weight"
EXPECTED = {
    "replay": "new_tile",
    "difficulty": "valid_proof",
    "gpu_type": "valid_proof",
    "forged": "valid_proof",
    "theft": "valid_proof",
    "precompute": "on_time",
    "edited_target": "issued_job",
}
# Easier by a factor that keeps the tests' 1 in 8 chance to win below one.
EASIER_FACTOR = 4


def _weights(seed=1):
    return np.random.default_rng(seed).standard_normal((256, K), dtype=np.float32) * 0.02


def _run_dir(path, model, declared, description, changed_model=False):
    path.mkdir()
    meta = {
        "description": description,
        "model": str(model),
        "declared_model": str(declared),
        "changed_model": changed_model,
        "pouw_commit": "0123abc",
    }
    (path / "run.json").write_text(json.dumps(meta))
    return path


def _record(run_dir, declared, served, relay_every=None):
    weights = DeclaredWeights({NAME: declared})
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=1, max_age_s=2, weights_key_interval_s=300)
    service = VerifierService(Verifier(issuer, weights, attribute_gpus=True))
    Recorder(run_dir / "recording.jsonl").attach(service, WIN)
    vsock, rsock = str(run_dir / "v.sock"), str(run_dir / "r.sock")
    server = service.start(vsock)
    relay_server = None
    if relay_every:
        cheats = all_cheats(max_age_s=2, matrix=declared, easier_factor=EASIER_FACTOR)
        relay = Relay(vsock, run_dir / "cheats.jsonl", cheats, every=relay_every, start_after=0)
        relay_server = relay.start(rsock)
    (run_dir / "serving_since").write_text(str(time.time()))
    try:
        client = RpcClient(rsock if relay_every else vsock)
        start = time.time()
        for seed in range(len(CHEATS) if relay_every else 2):
            job = client.call(PluginCall.GET_JOB, {"gpu_id": "GPU-real"})
            message = JobMessage.from_dict(job)
            A = random_activations(M, K, seed=seed)
            proof, _ = prove(message.header, message.listed_weights_keys(), A, served, seed=seed)
            client.call(PluginCall.SUBMIT_PROOF, {"plain_proof": proof.encode(), "mining_job": job})
            time.sleep(max(0.0, start + 0.8 * (seed + 1) - time.time()))
        time.sleep(4 if relay_every else 0)
        client.close()
    finally:
        if relay_server:
            stop_server(relay_server)
        stop_server(server)


def test_session_marks_every_cheat_with_the_check_that_caught_it(tmp_path):
    weights = torch.from_numpy(_weights()).to(torch.bfloat16)
    Bt = EncodedMatrix.encode(weights)
    codes = Bt.codes.copy()
    codes[0, 0] ^= 1
    changed = EncodedMatrix(codes, Bt.scales)
    declared = tmp_path / "declared"
    declared.mkdir()
    save_file({NAME: weights}, str(declared / "model.safetensors"))

    relay = _run_dir(tmp_path / "relay", declared, declared, "A relay sends cheated copies")
    _record(relay, Bt, Bt, relay_every=1)
    changed_model = _run_dir(tmp_path / "changed-model", tmp_path / "changed", declared, "A changed model", True)
    _record(changed_model, Bt, changed)

    session = build([relay, changed_model], gpu="CPU")
    assert session["format"] == FORMAT
    assert session["proof_format"] == {"gpu_type": "H100", "tile": [4, 64], "noise_rank": 32}
    relay_run, changed_run = session["runs"]
    assert session["recorded_utc"] == relay_run["started_utc"] <= changed_run["started_utc"]
    assert relay_run["versions"]["pouw_commit"] == "0123abc" and relay_run["versions"]["upstream_commit"] is None
    assert (relay_run["changed_model"], changed_run["changed_model"]) == (False, True)

    cheated = [p for p in relay_run["proofs"] if p["cheat"]]
    assert {p["cheat"] for p in cheated} == set(CHEATS)
    for p in cheated:
        assert not p["accepted"] and p["check"] == EXPECTED[p["cheat"]], p
        assert p["changes"]
    honest = [p for p in relay_run["proofs"] if not p["cheat"]]
    assert honest and all(p["accepted"] and p["work"] > 0 for p in honest)

    assert changed_run["proofs"] and all(
        p["cheat"] == "changed_model" and p["check"] == "declared_weights" for p in changed_run["proofs"]
    )
    assert relay_run["noisy_share"] is None and relay_run["proven_share"] is None


def test_changed_model_differs_from_the_declared_one_in_every_matrix(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    layer = "model.layers.0"
    tensors = {f"{layer}.{p}.weight": torch.from_numpy(_weights(i)).to(torch.bfloat16) for i, p in enumerate("abc")}
    tensors[f"{layer}.c.weight"][0] = 0
    tensors["model.embed_tokens.weight"] = torch.ones(4, 8, dtype=torch.bfloat16)
    save_file(tensors, str(src / "model.safetensors"))
    (src / "config.json").write_text("{}")
    main(["changed-model", str(src), str(dst)])

    declared = DeclaredWeights.from_safetensors([src / "model.safetensors"]).matrices
    changed = DeclaredWeights.from_safetensors([dst / "model.safetensors"]).matrices
    assert len(declared) == 3 and (dst / "config.json").exists()
    for name in declared:
        differing = np.argwhere(declared[name].codes != changed[name].codes)
        assert len(differing) == 1 and differing[0][0] == 0, name


def test_shares_count_only_work_after_serving_started(tmp_path):
    shapes = tmp_path / "gemm_shapes.jsonl"
    rows = [
        {"time": 1.0, "m": 4096, "n": 10, "k": 10, "outcome": "noisy"},
        {"time": 3.0, "m": 2048, "n": 10, "k": 10, "outcome": "noisy"},
        {"time": 4.0, "m": 512, "n": 10, "k": 10, "outcome": "small_batch"},
        {"time": 5.0, "m": 1536, "n": 10, "k": 10, "outcome": "small_batch"},
    ]
    shapes.write_text("\n".join(json.dumps(r) for r in rows))
    work = GemmWork.read(shapes, since=2.0)
    assert work.noisy_share() == 0.5
    proofs = [
        {"t": -1.0, "accepted": True, "work": 100_000},
        {"t": 0.5, "accepted": True, "work": 102_400},
        {"t": 1.0, "accepted": False, "work": 0},
        {"t": 2.0, "accepted": True, "work": 102_400},
    ]
    assert work.proven_share(proofs) == 0.5
    assert GemmWork.read(tmp_path / "missing.jsonl", since=0) is None


def test_run_json_without_changed_model_is_an_error(tmp_path):
    run = _run_dir(tmp_path / "honest", "/root/model", "/root/model", "An older run")
    meta = json.loads((run / "run.json").read_text())
    del meta["changed_model"]
    (run / "run.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="lacks changed_model"):
        build([run], gpu="CPU")


def test_missing_declared_weights_are_an_error(tmp_path):
    run = _run_dir(tmp_path / "honest", "/root/model", "/root/model", "Downloaded from a pod")
    (run / "recording.jsonl").write_text(json.dumps({"type": "settings", "tensor_parallel": 1}))
    with pytest.raises(ValueError, match="--weights"):
        build([run], gpu="CPU")


def test_easier_target_proof_is_genuine_except_for_the_win():
    Bt = EncodedMatrix.encode(_weights())
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    verifier = Verifier(issuer, DeclaredWeights({NAME: Bt}), attribute_gpus=True)

    class Client:
        def call(self, method, params):
            return verifier.issue(params).message().to_dict()

    honest = {"plain_proof": "", "mining_job": verifier.issue({"gpu_id": "GPU-real"}).message().to_dict()}
    cheat = EasierTarget(Bt, factor=EASIER_FACTOR)
    cheated, changes = cheat.apply(honest, Context(Client(), 0.0, {"gpu_id": "GPU-real"}))

    verdict = verifier.check(cheated["plain_proof"], cheated["mining_job"])
    assert not verdict.accepted and verdict.check == "valid_proof", verdict
    assert verdict.reason.startswith("proof verification failed")
    assert (verdict.n, verdict.k) == Bt.shape and verdict.gpu_id == "GPU-real"
    header = JobHeader(base64.b64decode(cheated["mining_job"]["incomplete_header_bytes"]))
    easier = Target(cheated["mining_job"]["target"]).easier(EASIER_FACTOR)
    assert Proof.decode(cheated["plain_proof"]).wins(header, easier.bits)[0]
    assert changes


def test_other_gpu_type_proof_is_one_upstream_accepts():
    Bt = EncodedMatrix.encode(_weights())
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    verifier = Verifier(issuer, DeclaredWeights({NAME: Bt}))

    class Client:
        def call(self, method, params):
            return verifier.issue(params).message().to_dict()

    cheated, changes = OtherGpuType(Bt).apply({}, Context(Client(), 0.0))
    header = JobMessage.from_dict(cheated["mining_job"]).header
    assert Proof.decode(cheated["plain_proof"]).wins(header)[0]
    verdict = verifier.check(cheated["plain_proof"], cheated["mining_job"])
    assert not verdict.accepted and verdict.check == "valid_proof", verdict
    assert verdict.reason == "format differs from the GPU prover's: gpu_type"
    assert changes


def test_easier_target_without_a_matrix_is_skipped():
    with pytest.raises(Skipped, match="--weights"):
        EasierTarget().apply({}, Context(None, 0.0))


@pytest.mark.parametrize("attribute_gpus", [False, True])
def test_theft_is_skipped_when_every_gpu_gets_the_shared_job(attribute_gpus):
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    verifier = Verifier(issuer, DeclaredWeights({}), attribute_gpus=attribute_gpus)

    class Client:
        def call(self, method, params):
            return verifier.issue(params).message().to_dict()

    honest = {"plain_proof": "", "mining_job": verifier.issue({"gpu_id": "GPU-real"}).message().to_dict()}
    if attribute_gpus:
        cheated, _ = OtherGpuJob().apply(honest, Context(Client(), 0.0))
        assert cheated["mining_job"] != honest["mining_job"]
    else:
        with pytest.raises(Skipped, match="attribution is off"):
            OtherGpuJob().apply(honest, Context(Client(), 0.0))
