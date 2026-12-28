"""The pouw command: python -m pouw <command>."""

from __future__ import annotations

import argparse
import ipaddress
import json
import signal
import threading
from dataclasses import asdict
from pathlib import Path

from .beacon.service import BeaconService
from .beacon.signatures import BeaconKey, BeaconPublicKey
from .json_rpc import DEFAULT_SOCKET, stop_server
from .prover import cpu_prover
from .record.coverage import RunCoverage
from .setup import checkpoint_download
from .setup.checkpoint_download import Checkpoint
from .setup.declared_weights import DeclaredWeights
from .setup.protocol_settings import MODEL_TABLE, ProtocolSettings
from .verifier import summary
from .verifier import transcript as transcript_check
from .verifier.commitments import CommittedTilesVerifier, picks_for
from .verifier.jobs import JobIssuer
from .verifier.service import VerifierService
from .verifier.transcript import TranscriptVerifier

LOCALHOST = "127.0.0.1"


def verify(args: argparse.Namespace) -> None:
    _refuse_remote(args)
    settings = ProtocolSettings.load(args.settings)
    weights = DeclaredWeights.from_safetensors(args.weights, settings.tensor_parallel)
    if not weights.matrices:
        raise SystemExit("the --weights files hold no transformer layer matrices to declare")
    verifier = CommittedTilesVerifier(_issuer(settings), weights, picks_for(settings.max_hidden_share))
    service = VerifierService(verifier, _ready(args.log))
    print(f"declared matrices: {len(weights.matrices)}", flush=True)
    _serve_until_stopped(service.start(args.socket, args.tcp), args.tcp or args.socket)


def beacon(args: argparse.Namespace) -> None:
    _refuse_remote(args)
    key = BeaconKey.load(_ready(args.key))
    print(f"public key: {key.public.raw.hex()}", flush=True)
    service = BeaconService(_issuer(ProtocolSettings.load(args.settings)), key)
    _serve_until_stopped(service.start(args.socket, args.tcp), args.tcp or args.socket)


def prove(args: argparse.Namespace) -> None:
    picks = picks_for(ProtocolSettings.load(args.settings).max_hidden_share)
    transcript = _ready(args.transcript)
    cpu_prover.run(args.weights, args.matrix, args.multiplications, args.m, picks, args.socket, args.tcp, transcript)


def check_transcript(args: argparse.Namespace) -> None:
    settings = ProtocolSettings.load(args.settings)
    weights = DeclaredWeights.from_safetensors(args.weights, settings.tensor_parallel)
    beacon_key = BeaconPublicKey(bytes.fromhex(args.beacon_key))
    verifier = TranscriptVerifier(_issuer(settings), weights, beacon_key, picks_for(settings.max_hidden_share))
    transcript_check.check(args.transcript, VerifierService(verifier, _ready(args.log)))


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
    """Prints the config file's values, or the values of the --get keys on one line."""
    values = asdict(ProtocolSettings.load(args.settings))
    model = asdict(Checkpoint.load(args.settings))
    if args.get:
        values |= {f"{MODEL_TABLE}.{key}": value for key, value in model.items()}
        print(*(values[key] for key in args.get))
        return
    lines = [f"{key} = {json.dumps(value)}" for key, value in values.items()]
    lines += ["", f"[{MODEL_TABLE}]", *(f"{key} = {json.dumps(value)}" for key, value in model.items())]
    print("\n".join(lines))


def _issuer(settings: ProtocolSettings) -> JobIssuer:
    return JobIssuer(settings.job_interval_s, settings.max_job_age_s, settings.weights_key_interval_s)


def _refuse_remote(args: argparse.Namespace) -> None:
    if args.tcp and not args.allow_remote and not _is_loopback(args.tcp[0]):
        raise SystemExit(f"--tcp {args.tcp[0]} accepts connections from other hosts; pass --allow-remote to allow it")


def _ready(path: Path | None) -> Path | None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _serve_until_stopped(server, address: object) -> None:
    """Serves until SIGTERM or SIGINT."""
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

    c = commands.add_parser("verify", help="issue jobs, and check commitments and openings")
    c.set_defaults(run=verify)
    c.add_argument("--weights", nargs="+", type=Path, required=True, help="safetensors files of the declared model")
    _add_address(c)
    _add_allow_remote(c)
    _add_settings(c)
    c.add_argument("--log", type=Path, help="append one JSON line per verdict")

    c = commands.add_parser("beacon", help="issue signed jobs and timestamp commitments, with no verifier")
    c.set_defaults(run=beacon)
    c.add_argument("--key", type=Path, required=True, help="file of the beacon's private key, made if missing")
    _add_address(c)
    _add_allow_remote(c)
    _add_settings(c)

    c = commands.add_parser("prove", help="commit to multiplications from the CPU prover, and open the picks")
    c.set_defaults(run=prove)
    c.add_argument("--weights", nargs="+", type=Path, required=True, help="safetensors files holding the matrix")
    c.add_argument("--matrix", required=True, help="tensor name, after fusing as vLLM does")
    _add_address(c)
    c.add_argument("--m", type=int, default=128, help="rows of activations")
    c.add_argument("--multiplications", type=int, default=3, help="multiplications to run, each under its own job")
    c.add_argument(
        "--transcript",
        type=Path,
        help="append the commitments and openings to this file, and ask the socket's beacon for jobs and timestamps",
    )
    _add_settings(c)

    c = commands.add_parser("check-transcript", help="check a transcript's commitments and openings, long after")
    c.set_defaults(run=check_transcript)
    c.add_argument("transcript", type=Path, help="file that prove --transcript wrote")
    c.add_argument("--weights", nargs="+", type=Path, required=True, help="safetensors files of the declared model")
    c.add_argument("--beacon-key", required=True, help="the beacon's public key, in hex, as the beacon prints it")
    _add_settings(c)
    c.add_argument("--log", type=Path, help="append one JSON line per verdict, for summarize")

    c = commands.add_parser("summarize", help="count a verifier log's verdicts and the work they imply")
    c.set_defaults(run=summarize)
    c.add_argument("log", type=Path)

    c = commands.add_parser("coverage", help="break a run's multiply-adds down by operation, and say which ran noisy")
    c.set_defaults(run=coverage)
    c.add_argument("runs", nargs="+", type=Path, help="run directories, with the logs that the plugin's patches write")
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
    c.add_argument("--get", nargs="+", metavar="KEY", help="print only these values; the model's are model.repo, ...")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.run(args)
