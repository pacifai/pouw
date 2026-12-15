"""Compare full and compact proofs through a real verifier in separate CPU processes.

Measures encoding, JSON serialization, Unix-socket RPC, verification, and the
reply. Proof generation is outside the measurement. This is not an inference
throughput benchmark. Run inside the Docker test image.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from pouw.json_rpc import RpcClient, stop_server
from pouw.prover.cpu_prover import prove, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import EncodedMatrix, PluginCall, Target
from pouw.upstream.known_weights import KnownWeightsProof
from pouw.verifier.checks import Verifier
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.service import VerifierService


def issuer(k):
    return JobIssuer(Target.for_win_probability(0.5, k), 3600, 3600, 3600)


def serve(pipe, socket_path, weights, job, log_path):
    torch.set_num_threads(1)
    jobs = issuer(weights.shape[1])
    jobs.remember(job)
    verifier = Verifier(jobs, DeclaredWeights({"benchmark.weight": weights}))
    with Path(log_path).open("w") as log, contextlib.redirect_stdout(log):
        server = VerifierService(verifier).start(socket_path=socket_path)
        try:
            pipe.send("ready")
            pipe.recv()
        finally:
            stop_server(server)


def summary(values):
    return {"median_ms": statistics.median(values), "p95_ms": float(np.percentile(values, 95))}


def benchmark(k, samples):
    rng = np.random.default_rng(19)
    weights = EncodedMatrix.encode(rng.standard_normal((4096, k), dtype=np.float32) * 0.02)
    job = issuer(k).current()
    proofs = []
    for index in range(samples + 2):
        proof, _ = prove(job.header, job.weights_keys, random_activations(64, k, seed=index), weights, seed=23)
        if proof is None:
            raise RuntimeError("could not prepare a winning proof")
        proofs.append(proof)

    ctx = mp.get_context("spawn")
    stages = {mode: {"encode": [], "rpc": [], "total": []} for mode in ("full", "compact")}
    processes, pipes, clients = [], [], {}
    with tempfile.TemporaryDirectory(prefix="pouw-rpc-") as directory:
        try:
            for mode in stages:
                socket_path = str(Path(directory) / f"{mode}.sock")
                parent, child = ctx.Pipe()
                process = ctx.Process(target=serve, args=(child, socket_path, weights, job, f"{directory}/{mode}.log"))
                process.start()
                processes.append(process)
                pipes.append(parent)
                child.close()
                if not parent.poll(60) or parent.recv() != "ready":
                    raise RuntimeError(f"{mode} verifier did not start")
                clients[mode] = RpcClient(socket_path)
            cold = {}
            for index, proof in enumerate(proofs):
                order = ("full", "compact") if index % 2 == 0 else ("compact", "full")
                for mode in order:
                    start = time.perf_counter_ns()
                    encoded = proof.encode() if mode == "full" else KnownWeightsProof.encode(proof)
                    encoded_at = time.perf_counter_ns()
                    result = clients[mode].call(
                        PluginCall.SUBMIT_PROOF, {"plain_proof": encoded, "mining_job": job.message().to_dict()}
                    )
                    end = time.perf_counter_ns()
                    if not result["accepted"]:
                        raise RuntimeError(f"{mode}: {result['reason']}")
                    durations = {
                        "encode": (encoded_at - start) / 1e6,
                        "rpc": (end - encoded_at) / 1e6,
                        "total": (end - start) / 1e6,
                    }
                    if index == 0:
                        cold[mode] = durations
                    if index >= 2:
                        for stage, duration in durations.items():
                            stages[mode][stage].append(duration)
        finally:
            for client in clients.values():
                client.close()
            for pipe, process in zip(pipes, processes):
                if process.is_alive():
                    pipe.send("stop")
                process.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join()
                pipe.close()
    ratios = [b / a - 1 for a, b in zip(stages["full"]["total"], stages["compact"]["total"])]
    return {
        "shape_m_n_k": [64, 4096, k],
        "samples_per_mode": samples,
        "warmups_per_mode": 2,
        "cold_first_request_ms": cold,
        "timings": {
            mode: {stage: summary(values) for stage, values in stages.items()} for mode, stages in stages.items()
        },
        "median_paired_total_change_percent": 100 * statistics.median(ratios),
        "all_accepted": True,
        "sample_ms": stages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--k", type=int, action="append")
    args = parser.parse_args()
    if args.samples < 3 or any(k < 1024 or k % 512 for k in args.k or []):
        parser.error("require at least 3 samples and k >= 1024 divisible by 512")
    torch.set_num_threads(1)
    print(
        json.dumps({"scope": "local CPU proof submission; separate verifier processes; no inference measured"}),
        flush=True,
    )
    for k in args.k or (4096, 14336):
        print(json.dumps(benchmark(k, args.samples)), flush=True)


if __name__ == "__main__":
    main()
