"""Shared by the tests: a small declared matrix, and a prover that can be made to misbehave one step at a time."""

from dataclasses import asdict

import numpy as np

from pouw.hash_tree import HashTree
from pouw.prover.cpu_prover import random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import GPU_FORMAT, GPU_TILE, CommittedProduct
from pouw.verifier.commitments import NO_HASH, Commitment, CommitmentCall, CommittedTilesVerifier, ProductClaim
from pouw.verifier.jobs import JobIssuer

# K is the smallest inner dimension upstream's library takes, and M is 16 tiles' worth of activation rows.
K, M, N = 1024, 64, 256
TILES = (M // GPU_TILE.rows) * (N // GPU_TILE.cols)
NAME = "model.layers.0.self_attn.o_proj.weight"
# Few enough that a commitment opens about a quarter of its tiles.
PICKS = 20
KEY_S = 300


def random_weights(shape=(N, K), seed=1):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32) * 0.02


def new_issuer():
    return JobIssuer(interval_s=60, max_age_s=60, weights_key_interval_s=KEY_S)


def new_verifier(tensors, tensor_parallel=1):
    return CommittedTilesVerifier(new_issuer(), DeclaredWeights.encode(tensors, tensor_parallel), picks=PICKS)


class Direct:
    """Calls the verifier in process, and keeps the lines its service would log."""

    def __init__(self, verifier, now=None):
        self.verifier, self.now, self.log = verifier, now, []

    def call(self, method, params):
        verdict = (self.verifier.commit if method == CommitmentCall.COMMIT else self.verifier.open)(params, self.now)
        self.log.append(asdict(verdict))
        return asdict(verdict)

    def call_each(self, method, params):
        return [self.call(method, one) for one in params]


def tiles_of(job, B, seed=7, format=GPU_FORMAT, key_age=0, weights_keys=None):
    """Every tile's proof and hash of one multiplication under a job, and the claim that names it."""
    A = random_activations(M, K, seed=seed)
    product = CommittedProduct(job.header, weights_keys or job.weights_keys, A, B, format, key_age)
    proofs = [product.proof(row, col) for row, col in product.tile_corners()]
    hashes = [proof.tile_hash(job.header)[0] or NO_HASH for proof in proofs]
    claim = ProductClaim(*proofs[0].shape, proofs[0].activation_roots, proofs[0].weight_roots, proofs[0].weights_key)
    return proofs, hashes, claim


def commit(verifier, B, leaves=None, client=None, now=None, job=None, message=None, **how):
    """A commitment to every tile of one multiplication: the client, the verdict, the proofs, and the tree."""
    job = job or verifier.issuer.current()
    proofs, hashes, claim = tiles_of(job, B, **how)
    tree = HashTree(leaves or hashes)
    client = client or Direct(verifier, now)
    message = job.message().to_dict() if message is None else message
    params = {"mining_job": message, "root": tree.root.hex(), "products": [claim.to_dict()]}
    verdict = client.call(CommitmentCall.COMMIT, params)
    commitment = Commitment(job.header, tree.root, (claim,))
    picked = sorted(set(commitment.picks(PICKS))) if claim.tiles else []
    return client, {**verdict, "picked": picked}, proofs, tree


def open_tile(client, verdict, proofs, tree, index, proof=None, leaf=None):
    params = {
        "commitment": verdict["commitment"],
        "index": index,
        "plain_proof": (proof or proofs[index]).encode(),
        "path": [sibling.hex() for sibling in tree.path(index)],
    }
    if leaf is not None:
        params["leaf"] = leaf.hex()
    return client.call(CommitmentCall.OPEN, params)


def open_all(client, verdict, proofs, tree):
    return [open_tile(client, verdict, proofs, tree, index) for index in verdict["picked"]]
