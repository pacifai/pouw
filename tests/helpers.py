"""Shared by the tests: small declared matrices, and an honest prover that a test can make misbehave."""

import numpy as np

from pouw.beacon.issuer import KeyIssuer
from pouw.prover import Prover, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import GPU_TILE
from pouw.verifier.check import Verifier
from pouw.verifier.key_source import IssuedKeys

# K is the smallest inner dimension upstream's library takes, and M is 16 tiles' worth of activation rows.
K, M, N = 1024, 64, 256
TILES = (M // GPU_TILE.rows) * (N // GPU_TILE.cols)
O_PROJ = "model.layers.0.self_attn.o_proj.weight"
GATE_UP = "model.layers.0.mlp.gate_up_proj.weight"
# Few enough that a commitment to one multiplication opens about a quarter of its tiles.
PICKS = 20
W_INTERVAL_S, MAX_KEY_AGE_S, OPENING_WINDOW_S = 300, 60, 180


def random_weights(shape=(N, K), seed=1):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32) * 0.02


def new_issuer():
    return KeyIssuer(a_interval_s=60, w_interval_s=W_INTERVAL_S, keep_s=MAX_KEY_AGE_S + OPENING_WINDOW_S)


def new_verifier(tensors, tensor_parallel=1, picks=PICKS, **rules):
    weights = DeclaredWeights.quantize(tensors, tensor_parallel)
    return Verifier(IssuedKeys(new_issuer()), weights, picks, MAX_KEY_AGE_S, **rules)


def issue(verifier, now=None):
    """The keys' message from the verifier's own issuer."""
    return verifier.keys.issuer.issue(now).message()


def multiplied(keys_message, *matrices, m=M, picks=PICKS, seed=7, **options):
    """An honest prover that has multiplied random activations by each matrix, and hasn't committed yet."""
    prover = Prover(keys_message, picks)
    for i, B in enumerate(matrices):
        prover.multiply(random_activations(m, B.shape[1], seed + i), B, **options)
    return prover


def open_all(verifier, prover):
    return [verifier.open(opening) for opening in prover.openings()]
