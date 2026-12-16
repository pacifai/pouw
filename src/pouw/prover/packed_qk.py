"""Commit GPU digests for packed causal QK and open only the sampled tiles."""

from collections.abc import Iterator, Sequence

from ..hash_tree import HashTree
from ..upstream import GPU_FORMAT, GPU_TILE, CommittedProduct, JobMessage
from ..verifier.commitments import MAX_PRODUCTS, NO_HASH, Commitment, ProductClaim
from ..verifier.packed_qk import CAUSAL_QK


class PackedQKCommitter:
    """Keep both dynamic operands available until the last openTile call.

    Supply one 128 × 2 × 32 byte hash buffer per product, in schedule order.
    The verifier obtains its expected operand roots independently.
    """

    def __init__(self, job: JobMessage, products: Sequence[CommittedProduct], slots: Sequence[bytes]):
        if not 0 < len(products) <= MAX_PRODUCTS or len(products) != len(slots):
            raise ValueError("expected one hash buffer per packed QK product")
        self._job = job
        self._products = tuple(products)
        keys = job.listed_weights_keys()
        claims, leaves = [], []
        for product, hashes in zip(self._products, slots, strict=True):
            if product.header != job.header or product.weights_key not in keys:
                raise ValueError("packed QK product belongs to another job")
            if product.shape != CAUSAL_QK.shape[:2] or product.tile != GPU_TILE:
                raise ValueError("wrong packed QK geometry")
            sample = product.proof(0, 0)
            if sample.shape != CAUSAL_QK.shape or sample.format != GPU_FORMAT:
                raise ValueError("wrong packed QK proof format")
            claims.append(ProductClaim(*sample.shape, sample.activation_roots, sample.weight_roots, sample.weights_key))
            retained = CAUSAL_QK.compact(hashes)
            if NO_HASH in retained:
                raise ValueError("missing digest in a retained packed QK tile")
            leaves.extend(retained)
        if len(set(claims)) != len(claims):
            raise ValueError("duplicate packed QK product")
        self._tree = HashTree(leaves)
        self.commitment = Commitment(job.header, self._tree.root, tuple(claims), layout=CAUSAL_QK.layout)

    def commit_params(self) -> dict:
        """Parameters for commitTiles."""
        return {
            "mining_job": self._job.to_dict(),
            "layout": CAUSAL_QK.layout,
            "root": self._tree.root.hex(),
            "products": [claim.to_dict() for claim in self.commitment.products],
        }

    def openings(self, picks: int) -> Iterator[dict]:
        """One full proof per distinct pick, including the dynamic key rows."""
        if type(picks) is not int or picks <= 0:
            raise ValueError("expected a positive draw count")
        name = self.commitment.digest().hex()
        for index in sorted(set(self.commitment.picks(picks))):
            product, tile = divmod(index, CAUSAL_QK.tiles)
            proof = self._products[product].proof(*CAUSAL_QK.corners[tile])
            yield {
                "commitment": name,
                "index": index,
                "plain_proof": proof.encode(),
                "path": [sibling.hex() for sibling in self._tree.path(index)],
            }
