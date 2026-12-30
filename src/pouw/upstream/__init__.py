"""Upstream's proof library, pearl_mining, and its Python packages, in the protocol's terms.

Only this package imports them.

Upstream built its proofs for a blockchain, so its names come from mining: a
key is a block header, the prover's request for keys is a mining call, and an
opened tile is a plain proof with a certificate version. The rest of pouw sees
keys, quantized matrices, and opened tiles.
"""

from .keys import GET_KEYS, LISTED_WEIGHTS_KEYS, REPORT_WORK, ActivationsKey, Keys, RandomBytes, WeightsKey
from .merkle_tree import HASH_BYTES, LEAF_BYTES, MerkleTree
from .opened_tile import (
    GPU_FORMAT,
    GPU_TILE,
    GpuType,
    KeptProduct,
    NoisyProduct,
    OpenableProduct,
    OpenedTile,
    TileFormat,
    TileShape,
    gpu_format,
)
from .quantized_matrix import QuantizedMatrix
from .weight_tree import WeightTree

__all__ = [
    "GET_KEYS",
    "GPU_FORMAT",
    "GPU_TILE",
    "HASH_BYTES",
    "LEAF_BYTES",
    "LISTED_WEIGHTS_KEYS",
    "REPORT_WORK",
    "ActivationsKey",
    "GpuType",
    "KeptProduct",
    "Keys",
    "MerkleTree",
    "NoisyProduct",
    "OpenableProduct",
    "OpenedTile",
    "QuantizedMatrix",
    "RandomBytes",
    "TileFormat",
    "TileShape",
    "WeightTree",
    "WeightsKey",
    "gpu_format",
]
