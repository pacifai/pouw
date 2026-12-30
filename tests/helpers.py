"""Shared by the tests: small declared matrices, and an honest prover that a test can make misbehave."""

import numpy as np

from pouw.beacon.issuer import KeyIssuer
from pouw.prover import Prover, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.setup.router import Router
from pouw.upstream import GPU_TILE
from pouw.verifier.check import Verifier
from pouw.verifier.key_source import IssuedKeys

# K is the smallest inner dimension upstream's library takes, and M is 16 tiles' worth of activation rows.
K, M, N = 1024, 64, 256
TILES = (M // GPU_TILE.rows) * (N // GPU_TILE.cols)
O_PROJ = "model.layers.0.self_attn.o_proj.weight"
GATE_UP = "model.layers.0.mlp.gate_up_proj.weight"
EXPERTS_GATE_UP = "model.layers.0.mlp.experts.gate_up_proj.weight"
ROUTER = "model.layers.0.mlp.gate.weight"
# How many experts the tests' router sends each row to.
EXPERTS_PER_ROW = 2
# Few enough that a commitment to one multiplication opens about a quarter of its tiles.
PICKS = 20
W_INTERVAL_S, MAX_KEY_AGE_S, OPENING_WINDOW_S = 300, 60, 180


def random_weights(shape=(N, K), seed=1):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32) * 0.02


def expert_weights(experts, rows=64):
    """The gate and up matrices of a layer's experts, of `rows` rows each, and the router, named as in a checkpoint."""
    names = [f"model.layers.0.mlp.experts.{e}.{part}_proj.weight" for e in range(experts) for part in ("gate", "up")]
    matrices = {name: random_weights((rows, K), 100 + i) for i, name in enumerate(names)}
    return {**matrices, ROUTER: random_weights((experts, K), 99)}


def chosen_routing(experts, A=None):
    """The rows of A that each expert takes when expert_weights' router chooses them. A is multiplied's by default."""
    A = random_activations(M, K, 7) if A is None else A
    router = Router.declare(expert_weights(experts)[ROUTER], EXPERTS_PER_ROW)
    chosen = np.argsort(-(A.values() @ router.weights.T), axis=1)[:, :EXPERTS_PER_ROW]
    return [np.flatnonzero((chosen == expert).any(axis=1)).tolist() for expert in range(experts)]


def random_routing(experts, m=M, top_k=2, seed=5):
    """The same for a prover that makes the experts up."""
    rng = np.random.default_rng(seed)
    chosen = [set(rng.choice(experts, top_k, replace=False).tolist()) for _ in range(m)]
    return [[row for row in range(m) if expert in chosen[row]] for expert in range(experts)]


def new_issuer():
    return KeyIssuer(a_interval_s=60, w_interval_s=W_INTERVAL_S, keep_s=MAX_KEY_AGE_S + OPENING_WINDOW_S)


def new_verifier(tensors, tensor_parallel=1, picks=PICKS):
    weights = DeclaredWeights.quantize(tensors, tensor_parallel, EXPERTS_PER_ROW)
    return Verifier(IssuedKeys(new_issuer()), weights, picks, MAX_KEY_AGE_S)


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
