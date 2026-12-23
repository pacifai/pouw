"""The pouw command: python -m pouw <command>."""

from __future__ import annotations

import argparse
import ipaddress
import json
import signal
import threading
import tomllib
from dataclasses import asdict
from pathlib import Path

from .beacon.service import BeaconService
from .beacon.signatures import BeaconKey, BeaconPublicKey
from .cheats import all_cheats, load_matrix
from .cheats.relay import Relay
from .json_rpc import DEFAULT_SOCKET, stop_server
from .prover import cpu_prover
from .record import changed_model as changed_copy
from .record import session as session_file
from .record.coverage import RunCoverage
from .record.recorder import Recorder
from .setup import checkpoint_download
from .setup.checkpoint_download import Checkpoint
from .setup.declared_weights import DeclaredWeights
from .setup.protocol_settings import MODEL_TABLE, ProtocolSettings
from .verifier import summary
from .verifier import transcript as transcript_check
from .verifier.checks import Verifier
from .verifier.commitments import CommittedTilesVerifier, picks_for
from .verifier.jobs import JobIssuer
from .verifier.service import VerifierService
from .verifier.transcript import TranscriptVerifier

VERIFIER_SOCKET = "/tmp/verifier.sock"
# The smallest matrix in a Llama 3.1 8B layer, so the relay hashes little per cheat.
EASIER_TARGET_MATRIX = "model.layers.0.self_attn.o_proj.weight"
LOCALHOST = "127.0.0.1"


def verify(args: argparse.Namespace) -> None:
    _refuse_remote(args)
    settings = ProtocolSettings.load(args.settings)
    weights = DeclaredWeights.from_safetensors(args.weights, settings.tensor_parallel)
    if not weights.matrices:
        raise SystemExit("the --weights files hold no transformer layer matrices to declare")
    target = settings.target()
    issuer = _issuer(settings)
    if settings.committed_tiles:
        picks = picks_for(settings.max_hidden_share)
        verifier = CommittedTilesVerifier(issuer, weights, settings.attribute_gpus, picks)
    else:
        verifier = Verifier(issuer, weights, settings.attribute_gpus)
    service = VerifierService(verifier, _ready(args.log))
    if args.record:
        Recorder(_ready(args.record)).attach(service, settings.win_probability, settings.tensor_parallel)
    attribution = "on" if settings.attribute_gpus else "off"
    print(
        f"declared matrices: {len(weights.matrices)}; target bits {target.bits:#010x}; GPU attribution {attribution}",
        flush=True,
    )
    _serve_until_stopped(service.start(args.socket, args.tcp), args.tcp or args.socket)


def beacon(args: argparse.Namespace) -> None:
    _refuse_remote(args)
    key = BeaconKey.load(_ready(args.key))
    print(f"public key: {key.public.raw.hex()}", flush=True)
    service = BeaconService(_issuer(ProtocolSettings.load(args.settings)), key)
    _serve_until_stopped(service.start(args.socket, args.tcp), args.tcp or args.socket)


def prove(args: argparse.Namespace) -> None:
    settings = ProtocolSettings.load(args.settings)
    if args.transcript and not args.commit_tiles:
        raise SystemExit("--transcript takes committed tiles; pass --commit-tiles")
    picks = picks_for(settings.max_hidden_share) if args.commit_tiles else None
    transcript = _ready(args.transcript)
    cpu_prover.run(
        args.weights, args.matrix, args.proofs, args.m, args.gpu_id, args.socket, args.tcp, picks, transcript
    )


def check_transcript(args: argparse.Namespace) -> None:
    settings = ProtocolSettings.load(args.settings)
    weights = DeclaredWeights.from_safetensors(args.weights, settings.tensor_parallel)
    beacon_key = BeaconPublicKey(bytes.fromhex(args.beacon_key))
    verifier = TranscriptVerifier(_issuer(settings), weights, beacon_key, picks_for(settings.max_hidden_share))
    transcript_check.check(args.transcript, VerifierService(verifier, _ready(args.log)))


def relay(args: argparse.Namespace) -> None:
    settings = ProtocolSettings.load(args.settings)
    cheats = all_cheats(max_age_s=settings.max_job_age_s, matrix=load_matrix(args.weights, args.matrix))
    server = Relay(args.verifier, _ready(args.log), cheats, args.every, args.start_after).start(args.listen)
    _serve_until_stopped(server, f"{args.listen}, relaying to {args.verifier}")


def session(args: argparse.Namespace) -> None:
    for run in session_file.write(args.runs, args.out, args.gpu, args.weights)["runs"]:
        accepted = sum(p["accepted"] for p in run["proofs"])
        print(f"{run['name']}: {len(run['proofs'])} proofs, {accepted} accepted")


def summarize(args: argparse.Namespace) -> None:
    print(summary.summarize(args.log))


def coverage(args: argparse.Namespace) -> None:
    reports = [RunCoverage(run, args.config).report() for run in args.runs]
    print("\n\n".join(RunCoverage.table(r) for r in reports))
    if args.out:
        _ready(args.out).write_text(json.dumps(reports, indent=2) + "\n")


def fetch_tensors(args: argparse.Namespace) -> None:
    checkpoint_download.save(args.out, args.names, Checkpoint.load(args.settings))


def print_settings(args: argparse.Namespace) -> None:
    """Prints the config file with --set applied, or the values of the --get keys on one line."""
    overrides = {}
    for assignment in args.set:
        overrides |= tomllib.loads(assignment)
    values = asdict(ProtocolSettings.load(args.settings, overrides))
    model = asdict(Checkpoint.load(args.settings))
    if args.get:
        values |= {f"{MODEL_TABLE}.{key}": value for key, value in model.items()}
        print(*(_toml(values[key]) if isinstance(values[key], bool) else values[key] for key in args.get))
        return
    lines = [f"{key} = {_toml(value)}" for key, value in values.items()]
    lines += ["", f"[{MODEL_TABLE}]", *(f"{key} = {_toml(value)}" for key, value in model.items())]
    print("\n".join(lines))


def _toml(value: bool | int | float | str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value) if isinstance(value, str) else repr(value)


def changed_model(args: argparse.Namespace) -> None:
    print(f"changed one weight in each of {changed_copy.write(args.src, args.dst)} declared matrices")


def _issuer(settings: ProtocolSettings) -> JobIssuer:
    return JobIssuer(
        settings.target(), settings.job_interval_s, settings.max_job_age_s, settings.weights_key_interval_s
    )


def _refuse_remote(args: argparse.Namespace) -> None:
    if args.tcp and not args.allow_remote and not _is_loopback(args.tcp[0]):
        raise SystemExit(f"--tcp {args.tcp[0]} accepts connections from other hosts; pass --allow-remote to allow it")


def _ready(path: Path | None) -> Path | None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _serve_until_stopped(server, address: object) -> None:
    """Serves until SIGTERM, which run_e2e.sh sends, or SIGINT, from Ctrl-C in a terminal."""
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    print(f"listening on {address}", flush=True)
    stop.wait()
    stop_server(server)


def _tcp(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    return host or LOCALHOST, int(port)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _add_address(p: argparse.ArgumentParser) -> None:
    p.add_argument("--socket", default=DEFAULT_SOCKET, help="Unix socket the plugin connects to")
    p.add_argument(
        "--tcp", type=_tcp, metavar="[HOST:]PORT", help=f"use TCP instead of a Unix socket, on {LOCALHOST} by default"
    )


def _add_allow_remote(p: argparse.ArgumentParser) -> None:
    p.add_argument("--allow-remote", action="store_true", help="let --tcp listen on an address other hosts can reach")


def _add_settings(p: argparse.ArgumentParser) -> None:
    p.add_argument("--settings", type=Path, help="config file, as pouw.toml; keys listed in CONTRIBUTING.md")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pouw", description="Proof of useful work on inference.")
    commands = p.add_subparsers(dest="command", required=True)

    c = commands.add_parser("verify", help="issue jobs and check every proof")
    c.set_defaults(run=verify)
    c.add_argument("--weights", nargs="+", type=Path, required=True, help="safetensors files of the declared model")
    _add_address(c)
    _add_allow_remote(c)
    _add_settings(c)
    c.add_argument("--log", type=Path, help="append one JSON line per verdict")
    c.add_argument("--record", type=Path, help="record every job and proof, for the session file")

    c = commands.add_parser("beacon", help="issue signed jobs and timestamp commitments, with no verifier")
    c.set_defaults(run=beacon)
    c.add_argument("--key", type=Path, required=True, help="file of the beacon's private key, made if missing")
    _add_address(c)
    _add_allow_remote(c)
    _add_settings(c)

    c = commands.add_parser("prove", help="send proofs from the CPU prover")
    c.set_defaults(run=prove)
    c.add_argument("--weights", nargs="+", type=Path, required=True, help="safetensors files holding the matrix")
    c.add_argument("--matrix", required=True, help="tensor name, after fusing as vLLM does")
    _add_address(c)
    c.add_argument("--m", type=int, default=128, help="rows of activations")
    c.add_argument("--proofs", type=int, default=3, help="winning tiles to send")
    c.add_argument("--gpu-id", help="GPU ID to send with each job request")
    c.add_argument("--commit-tiles", action="store_true", help="commit to every tile and open the picked ones")
    c.add_argument(
        "--transcript",
        type=Path,
        help="with --commit-tiles: append the commitments and openings to this file, and ask the socket's beacon "
        "for jobs and timestamps",
    )
    _add_settings(c)

    c = commands.add_parser("check-transcript", help="check a transcript's commitments and openings, long after")
    c.set_defaults(run=check_transcript)
    c.add_argument("transcript", type=Path, help="file that prove --transcript wrote")
    c.add_argument("--weights", nargs="+", type=Path, required=True, help="safetensors files of the declared model")
    c.add_argument("--beacon-key", required=True, help="the beacon's public key, in hex, as the beacon prints it")
    _add_settings(c)
    c.add_argument("--log", type=Path, help="append one JSON line per verdict, for summarize")

    c = commands.add_parser("relay", help="pass calls to the verifier, and send cheated copies of real proofs")
    c.set_defaults(run=relay)
    c.add_argument("--listen", default=DEFAULT_SOCKET, help="socket the plugin connects to")
    c.add_argument("--verifier", default=VERIFIER_SOCKET, help="the verifier's socket")
    c.add_argument("--log", type=Path, required=True, help="append one JSON line per cheated submission")
    c.add_argument("--every", type=int, default=8, help="send a cheat after every N-th honest proof")
    c.add_argument("--start-after", type=int, default=4, help="honest proofs to pass before the first cheat")
    _add_settings(c)
    c.add_argument("--weights", nargs="+", type=Path, required=True, help="safetensors files of the declared model")
    c.add_argument("--matrix", default=EASIER_TARGET_MATRIX, help="declared matrix the easier-target cheat proves with")

    c = commands.add_parser("session", help="check recorded runs again and write the session file")
    c.set_defaults(run=session)
    c.add_argument("runs", nargs="+", type=Path, help="run directories from scripts/run_e2e.sh with RECORD=1")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--gpu", help="the GPU's name, as nvidia-smi reports it")
    c.add_argument("--weights", nargs="+", type=Path, help="declared weights, if not at the path in run.json")

    c = commands.add_parser("summarize", help="count a verifier log's verdicts and the work they imply")
    c.set_defaults(run=summarize)
    c.add_argument("log", type=Path)

    c = commands.add_parser("coverage", help="break a run's multiply-adds down by operation, and what covered them")
    c.set_defaults(run=coverage)
    c.add_argument("runs", nargs="+", type=Path, help="run directories from scripts/run_e2e.sh with STEPS=1 SHAPES=1")
    c.add_argument("--config", type=Path, help="the model's config.json, if not in the run directory")
    c.add_argument("--out", type=Path, help="write the reports as JSON")

    c = commands.add_parser("fetch-tensors", help="download single tensors from a Hugging Face checkpoint")
    c.set_defaults(run=fetch_tensors)
    c.add_argument("out", type=Path)
    c.add_argument("names", nargs="+")
    _add_settings(c)

    c = commands.add_parser("settings", help="print the config file's values, for the scripts")
    c.set_defaults(run=print_settings)
    _add_settings(c)
    c.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="replace a protocol setting")
    c.add_argument("--get", nargs="+", metavar="KEY", help="print only these values; the model's are model.repo, ...")

    c = commands.add_parser("changed-model", help="copy a checkpoint with one weight changed in every declared matrix")
    c.set_defaults(run=changed_model)
    c.add_argument("src", type=Path)
    c.add_argument("dst", type=Path)
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.run(args)
