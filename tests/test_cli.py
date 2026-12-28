"""The commands: a prover against a live verifier, and against a beacon with the transcript checked afterward."""

import json
import threading

import pytest
import torch
from helpers import MAX_KEY_AGE_S, O_PROJ, PICKS, M, new_verifier, random_weights
from safetensors.torch import save_file

from pouw.beacon.issuer import KeyIssuer
from pouw.beacon.service import BeaconService
from pouw.beacon.signatures import BeaconKey
from pouw.cli import _tcp, main
from pouw.commitment import picks_for
from pouw.json_rpc import start_server, stop_server
from pouw.verifier.service import PARALLEL, VerifierService


@pytest.fixture
def prove(tmp_path):
    """The prove command's arguments, with a settings file that asks for few picks."""
    settings, weights = tmp_path / "settings.toml", tmp_path / "weights.safetensors"
    settings.write_text(f"proven_share = 0.1\nmax_key_age_s = {MAX_KEY_AGE_S}\n")
    assert picks_for(0.1) == PICKS
    save_file({O_PROJ: torch.from_numpy(random_weights()).to(torch.bfloat16)}, str(weights))
    files = ["--weights", str(weights), "--settings", str(settings)]
    return ["prove", *files, "--matrix", O_PROJ, O_PROJ, "--m", str(M), "--commitments", "1"], files


def test_prove_commits_to_a_live_verifier(prove, tmp_path, capsys):
    verifier, sock, log = new_verifier({O_PROJ: random_weights()}), str(tmp_path / "pouw.sock"), tmp_path / "log.jsonl"
    service = VerifierService(verifier, verifier.keys.issuer, log)
    server = start_server(service.dispatch, sock, parallel=PARALLEL)
    try:
        main([*prove[0], "--socket", sock])
    finally:
        stop_server(server)
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["commitment"] == "ok" and result["opened"].split(" of ")[0] == result["opened"].split(" of ")[1]
    main(["credit", str(log)])
    assert "commitments with every pick opened: 1" in capsys.readouterr().out


def test_transcript_is_checked_without_the_beacon(prove, tmp_path, capsys):
    sock, transcript, log = str(tmp_path / "beacon.sock"), tmp_path / "transcript.jsonl", tmp_path / "log.jsonl"
    key = BeaconKey.load(tmp_path / "beacon.key")
    server = start_server(BeaconService(KeyIssuer(5, 300), key).dispatch, sock)
    try:
        main([*prove[0], "--socket", sock, "--transcript", str(transcript)])
    finally:
        stop_server(server)
    public = key.public.raw.hex()
    main(["check-transcripts", str(transcript), str(transcript), *prove[1], "--beacon-key", public, "--log", str(log)])
    main(["credit", str(log)])
    # The transcript was given twice, and counts once.
    out = capsys.readouterr().out
    assert "commitments: 1  refused: 1" in out and "commitments with every pick opened: 1" in out


def test_check_transcripts_refuses_a_missing_file_and_a_used_log(prove, tmp_path):
    transcript, used, key = tmp_path / "transcript.jsonl", tmp_path / "log.jsonl", ["--beacon-key", "00" * 32]
    with pytest.raises(SystemExit, match="no such transcript: .*transcript.jsonl"):
        main(["check-transcripts", str(transcript), *prove[1], *key])
    for path in (transcript, used):
        path.touch()
    with pytest.raises(SystemExit, match="would count twice"):
        main(["check-transcripts", str(transcript), *prove[1], *key, "--log", str(used)])


def test_tcp_defaults_to_localhost_and_other_hosts_need_a_flag(tmp_path):
    assert _tcp("5000") == ("127.0.0.1", 5000) and _tcp("0.0.0.0:5000") == ("0.0.0.0", 5000)
    with pytest.raises(SystemExit, match="--allow-remote"):
        main(["verify", "--weights", str(tmp_path / "none.safetensors"), "--tcp", "0.0.0.0:5000"])


def test_prove_refuses_a_batch_smaller_than_a_tile(prove):
    with pytest.raises(SystemExit, match="--m takes at least 4"):
        main([*prove[0], "--m", "3"])


def test_verifier_refuses_to_start_with_nothing_declared(tmp_path):
    save_file({"model.embed_tokens.weight": torch.zeros(8, 16, dtype=torch.bfloat16)}, str(tmp_path / "m.safetensors"))
    with pytest.raises(SystemExit, match="no transformer layer matrices"):
        main(["verify", "--weights", str(tmp_path / "m.safetensors")])


def test_verify_serves_until_it_is_told_to_stop(prove, tmp_path, monkeypatch):
    handlers = {}
    monkeypatch.setattr("pouw.cli.signal.signal", lambda sig, handler: handlers.setdefault(sig, handler))
    sock = str(tmp_path / "pouw.sock")
    serving = threading.Thread(target=main, args=(["verify", *prove[1], "--socket", sock],))
    serving.start()
    while len(handlers) < 2:
        serving.join(0.05)
        assert serving.is_alive()
    main([*prove[0], "--socket", sock])
    for handler in handlers.values():
        handler()
    serving.join(10)
    assert not serving.is_alive()
