"""Upstream's proof library, pearl_mining, and its Python packages, in the protocol's terms.

Only this package imports them.

Upstream built its proofs for a blockchain, so its names come from mining. A
job is a block header, the job request and the proof submission are mining
calls, a proof's format is a certificate version, and the headers that key the
weight side are a job's ancestors. The rest of pouw sees a job, its weights
keys, and a proof.
"""

from .calls import KeysMessage, PluginCall
from .keys import LISTED_WEIGHTS_KEYS, ActivationsKey, RandomBytes, WeightsKey
from .opened_tile import (
    GPU_FORMAT,
    GPU_TILE,
    PROOF_FORMAT_VERSION,
    GpuType,
    NoisyProduct,
    OpenedTile,
    TileFormat,
    TileShape,
    WeightTree,
)
from .quantized_matrix import QuantizedMatrix

__all__ = [
    "GPU_FORMAT",
    "GPU_TILE",
    "PROOF_FORMAT_VERSION",
    "LISTED_WEIGHTS_KEYS",
    "WeightTree",
    "NoisyProduct",
    "QuantizedMatrix",
    "GpuType",
    "ActivationsKey",
    "KeysMessage",
    "PluginCall",
    "OpenedTile",
    "TileFormat",
    "RandomBytes",
    "TileShape",
    "WeightsKey",
]
