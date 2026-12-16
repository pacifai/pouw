"""Checking a proof must let other Python threads run.

The verifier serves each connection on its own thread. If upstream's library
held Python's global interpreter lock (GIL) while it recomputes a tile, one
check would stop every other thread until it finished, and the verifier would
use one core however many it has. patches/0007-release-gil-in-verify.patch
releases the GIL around the recomputation.
"""

import threading
import time

import numpy as np
import pytest

from pouw.prover.cpu_prover import random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import CommittedProduct, Proof, Target
from pouw.verifier.jobs import JobIssuer

N, K = 256, 4096  # wide enough that one check takes tens of milliseconds
CHECKS = 6
SLEEP_S = 0.001
MIN_TURNS_PER_CHECK = 5
NAME = "model.layers.0.self_attn.o_proj.weight"


@pytest.mark.parametrize("check", [Proof.wins, Proof.tile_hash])
def test_checking_a_proof_lets_other_threads_run(check):
    weights = np.random.default_rng(1).standard_normal((N, K), dtype=np.float32) * 0.02
    job = JobIssuer(Target.for_win_probability(1 / 4, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    job = job.current()
    B = DeclaredWeights.encode({NAME: weights}).matrices[NAME]
    proof = CommittedProduct(job.header, job.weights_keys, random_activations(64, K, seed=7), B).proof(0, 0)

    stop = threading.Event()
    ticks: list[float] = []

    def count():
        # Each pass needs the GIL, so a thread that holds it elsewhere stops the count.
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(SLEEP_S)

    counter = threading.Thread(target=count)
    counter.start()
    time.sleep(0.05)  # let the counter settle into its loop

    windows = []
    for _ in range(CHECKS):
        start = time.perf_counter()
        check(proof, job.header)
        windows.append((start, time.perf_counter()))

    stop.set()
    counter.join()

    check_s = sum(end - start for start, end in windows)
    turns = sum(1 for t in ticks for start, end in windows if start <= t <= end)
    print(
        f"{CHECKS} checks took {check_s * 1000:.0f} ms; the counter ran {turns} times "
        f"during them, about {check_s / SLEEP_S:.0f} if never blocked"
    )
    # A library that holds the GIL for each whole check leaves the counter one or two turns a check.
    assert turns >= MIN_TURNS_PER_CHECK * CHECKS
