"""The pouw command: python -m pouw <command>."""

from __future__ import annotations

import argparse
import ipaddress
import json
import signal
import sys
import threading
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TextIO

from . import prover
from .beacon.issuer import KeyIssuer
from .beacon.service import BeaconService
from .beacon.signatures import BeaconKey, BeaconPublicKey
from .commitment import picks_for
from .committer import Committer, GpuMemory, HostMemory, KeyWatcher
from .coverage import RunCoverage
from .json_rpc import DEFAULT_SOCKET, Dispatch, RpcClient, start_server, stop_server
from .opener import Openers
from .setup import checkpoint_download
from .setup.checkpoint_download import Checkpoint
from .setup.declared_weights import DeclaredWeights
from .setup.settings import MODEL_TABLE, OPENING_WINDOW_S, Settings
from .upstream import GET_KEYS, GPU_TILE, gpu_format
from .verifier import credit
from .verifier.check import Verifier
from .verifier.key_source import IssuedKeys, KeySource, SignedKeys
from .verifier.service import PARALLEL, VerifierService

LOCALHOST = "127.0.0.1"


def verify(args: argparse.Namespace) -> None:
    _refuse_remote(args)
    settings = Settings.load(args.settings)
    issuer = KeyIssuer(settings.a_interval_s, settings.w_interval_s, settings.max_key_age_s + OPENING_WINDOW_S)
    verifier = _verifier(IssuedKeys(issuer), args.weights, settings)
    service = VerifierService(verifier, issuer, _ready(args.log))
    print(f"declared matrices: {len(verifier.weights.matrices)}", flush=True)
    _serve_until_stopped(service.dispatch, args, PARALLEL)


def beacon(args: argparse.Namespace) -> None:
    _refuse_remote(args)
    key = BeaconKey.load(_ready(args.key))
    print(f"public key: {key.public.raw.hex()}", flush=True)
    settings = Settings.load(args.settings)
    service = BeaconService(KeyIssuer(settings.a_interval_s, settings.w_interval_s), key)
    _serve_until_stopped(service.dispatch, args)


def prove(args: argparse.Namespace) -> None:
    if args.m < GPU_TILE.rows:
        raise SystemExit(f"--m takes at least {GPU_TILE.rows}, the rows of a tile")
    settings = Settings.load(args.settings)
    declared = DeclaredWeights.from_safetensors(args.weights, settings.tensor_parallel).matrices
    matrices, picks = [declared[name] for name in args.matrix], picks_for(settings.proven_share)
    client = RpcClient(args.socket, args.tcp)
    try:
        prover.run(
            matrices, args.commitments, args.m, picks, client, _recipient(args, client), gpu_format(settings.gpu_type)
        )
    finally:
        client.close()


def commit(args: argparse.Namespace) -> None:
    settings = Settings.load(args.settings)
    if settings.tensor_parallel != 1:
        raise SystemExit("commit takes one GPU for now, not a model split across several")
    # The process starts with the server, which takes far longer to be ready.
    gpu = GpuMemory.shared(args.memory, sys.stdin.readline)
    host = HostMemory(int(args.host_memory_gb * 1e9))
    openers = Openers(args.openers, host.path)
    openers.warm_up(args.openers)
    watcher = KeyWatcher(partial(RpcClient(args.socket, args.tcp).call, GET_KEYS))
    watcher.ask()
    threading.Thread(target=watcher.watch, daemon=True).start()
    with _ready(args.log).open("a") if args.log else nullcontext(sys.stderr) as log:
        report = partial(_log_line, log)
        report({"openers": args.openers, "host_gb": args.host_memory_gb, "pin_error": host.pin_error})
        Committer(
            gpu,
            host,
            openers,
            DeclaredWeights.from_safetensors(args.weights),
            watcher,
            _recipient(args, RpcClient(args.socket, args.tcp)),
            settings,
            release=_release,
            report=report,
            wait_s=args.wait_s,
            copy_all=args.copy_all,
        ).run(sys.stdin)
    openers.close()


def _release(start: int) -> None:
    """Tells the feed. One write for the line, since two threads call this."""
    sys.stdout.write(f"{start}\n")
    sys.stdout.flush()


def check_transcripts(args: argparse.Namespace) -> None:
    if missing := [str(path) for path in args.transcripts if not path.exists()]:
        raise SystemExit(f"no such transcript: {', '.join(missing)}")
    if args.log and args.log.exists():
        raise SystemExit(f"{args.log} exists; a multiplication checked again into the same log would count twice")
    keys = SignedKeys(BeaconPublicKey(bytes.fromhex(args.beacon_key)))
    verifier = _verifier(keys, args.weights, Settings.load(args.settings))
    service = VerifierService(verifier, log_path=_ready(args.log))
    for transcript in args.transcripts:
        service.check_transcript(transcript)


def print_credit(args: argparse.Namespace) -> None:
    print(credit.report(args.log))


def coverage(args: argparse.Namespace) -> None:
    reports = [RunCoverage(run, args.config).report() for run in args.runs]
    print("\n\n".join(RunCoverage.table(r) for r in reports))
    if args.out:
        _ready(args.out).write_text(json.dumps(reports, indent=2) + "\n")


def fetch_tensors(args: argparse.Namespace) -> None:
    checkpoint_download.save(args.out, args.names, Checkpoint.load(args.settings))


def print_settings(args: argparse.Namespace) -> None:
    values = asdict(Settings.load(args.settings))
    values |= {f"{MODEL_TABLE}.{key}": value for key, value in asdict(Checkpoint.load(args.settings)).items()}
    if unknown := [key for key in args.keys if key not in values]:
        raise SystemExit(f"unknown keys {', '.join(unknown)}; known: {', '.join(values)}")
    print(*(values[key] for key in args.keys))


def _verifier(keys: KeySource, paths: list[Path], settings: Settings) -> Verifier:
    weights = DeclaredWeights.from_safetensors(paths, settings.tensor_parallel)
    if not weights.matrices:
        raise SystemExit("the --weights files hold no transformer layer matrices to declare")
    picks = picks_for(settings.proven_share)
    return Verifier(keys, weights, picks, settings.max_key_age_s, settings.wrong_tile_voids, settings.gpu_type)


def _log_line(file: TextIO, line: dict) -> None:
    file.write(json.dumps(line) + "\n")
    file.flush()


def _recipient(args: argparse.Namespace, client: RpcClient) -> prover.LiveVerifier | prover.Transcript:
    """Where the prover's commitments go. Openings take a connection of their own."""
    if args.transcript:
        return prover.Transcript(client, _ready(args.transcript), args.keep_openings_of_one_in)
    return prover.LiveVerifier(client, RpcClient(args.socket, args.tcp))


def _refuse_remote(args: argparse.Namespace) -> None:
    if args.tcp and not args.allow_remote and not _is_loopback(args.tcp[0]):
        raise SystemExit(f"--tcp {args.tcp[0]} accepts connections from other hosts; pass --allow-remote to allow it")


def _ready(path: Path | None) -> Path | None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _serve_until_stopped(dispatch: Dispatch, args: argparse.Namespace, parallel: frozenset[str] = frozenset()) -> None:
    """Serves until SIGTERM or SIGINT."""
    server = start_server(dispatch, args.socket, args.tcp, parallel)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    print(f"listening on {args.tcp or args.socket}", flush=True)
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


def _add_transcript(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--transcript", type=Path, help="append to this file instead, with a beacon at the socket and no verifier"
    )
    p.add_argument(
        "--keep-openings-of-one-in",
        type=int,
        default=1,
        help="keep every commitment in the transcript, and the openings of about one in this many",
    )


def _add_settings(p: argparse.ArgumentParser) -> None:
    p.add_argument("--settings", type=Path, help="config file, as pouw.toml")


def _add_weights(p: argparse.ArgumentParser) -> None:
    p.add_argument("--weights", nargs="+", type=Path, required=True, help="safetensors files of the declared model")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pouw", description="Proof of useful work on inference.")
    commands = p.add_subparsers(dest="command", required=True)

    c = commands.add_parser("verify", help="issue keys, and check commitments and openings as they arrive")
    c.set_defaults(run=verify)
    _add_weights(c)
    _add_address(c)
    _add_allow_remote(c)
    _add_settings(c)
    c.add_argument("--log", type=Path, help="append one JSON line per verdict, for credit")

    c = commands.add_parser("beacon", help="issue signed keys and timestamp commitments, with no verifier")
    c.set_defaults(run=beacon)
    c.add_argument("--key", type=Path, required=True, help="file of the beacon's private key, made if missing")
    _add_address(c)
    _add_allow_remote(c)
    _add_settings(c)

    c = commands.add_parser("prove", help="run the CPU prover on random activations")
    c.set_defaults(run=prove)
    _add_weights(c)
    c.add_argument("--matrix", nargs="+", required=True, help="matrices to multiply by, named as vLLM fuses them")
    _add_address(c)
    c.add_argument("--m", type=int, default=128, help="rows of activations")
    c.add_argument("--commitments", type=int, default=3, help="commitments to make")
    _add_transcript(c)
    _add_settings(c)

    c = commands.add_parser("commit", help="commit to what a GPU computes; pouw.gpu_feed starts it inside the server")
    c.set_defaults(run=commit)
    c.add_argument(
        "--memory",
        required=True,
        help="cuda, for the server's memory on the GPU, or in tests a file descriptor",
    )
    c.add_argument(
        "--host-memory-gb",
        type=float,
        default=20,
        help="for the hashes of about 20 seconds, and picked activations",
    )
    c.add_argument(
        "--wait-s",
        type=float,
        help="seconds after the next key for the last pass under a key; a quarter of what is left",
    )
    c.add_argument(
        "--copy-all",
        action="store_true",
        help="copy every activation to the host at once, for a GPU with little memory",
    )
    c.add_argument("--openers", type=int, default=4, help="processes that open the picked tiles")
    _add_weights(c)
    _add_address(c)
    _add_transcript(c)
    _add_settings(c)
    c.add_argument("--log", type=Path, help="append one JSON line for each key's commitments, and for their openings")

    c = commands.add_parser("check-transcripts", help="check transcripts, long after the prover wrote them")
    c.set_defaults(run=check_transcripts)
    c.add_argument(
        "transcripts",
        nargs="+",
        type=Path,
        help="files that prove --transcript wrote; a multiplication in several of them is credited once, so name every "
        "transcript of the time in question",
    )
    _add_weights(c)
    c.add_argument("--beacon-key", required=True, help="the beacon's public key, in hex, as the beacon prints it")
    _add_settings(c)
    c.add_argument("--log", type=Path, help="new file for one JSON line per verdict, for credit")

    c = commands.add_parser("credit", help="add up the work that a verifier's log credits")
    c.set_defaults(run=print_credit)
    c.add_argument("log", type=Path)

    c = commands.add_parser("coverage", help="break a GPU run's multiply-adds down by operation and what ran noisy")
    c.set_defaults(run=coverage)
    c.add_argument("runs", nargs="+", type=Path, help="run directories, with the logs that the plugin's patches write")
    c.add_argument("--config", type=Path, help="the model's config.json, if not in the run directory")
    c.add_argument("--out", type=Path, help="write the reports as JSON")

    c = commands.add_parser("fetch-tensors", help="download single tensors from a Hugging Face checkpoint")
    c.set_defaults(run=fetch_tensors)
    c.add_argument("out", type=Path)
    c.add_argument("names", nargs="+")
    _add_settings(c)

    c = commands.add_parser("settings", help="print values of the config file on one line, for the scripts")
    c.set_defaults(run=print_settings)
    c.add_argument("keys", nargs="+", metavar="KEY", help="a key of the file; the model's are model.repo, ...")
    _add_settings(c)
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.run(args)
