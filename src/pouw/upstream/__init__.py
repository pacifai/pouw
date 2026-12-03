"""Upstream's proof library, pearl_mining, and its Python packages, in the protocol's terms.

Only this package imports them.

Upstream built its proofs for a blockchain, so its names come from mining. A
job is a block header, the job request and the proof submission are mining
calls, a proof's format is a certificate version, the target sits in the
header's nbits field, and the headers that key the weight side are a job's
ancestors. The rest of pouw sees a job, its weights keys, a proof, a target,
and a tile's chance to win.
"""

from .calls import JobMessage, PluginCall
from .encoding import EncodedMatrix
from .job_header import WEIGHTS_KEYS_PER_JOB, JobHeader, RandomBytes, WeightsKey
from .proofs import (
    GPU_FORMAT,
    GPU_TILE,
    PROOF_FORMAT_VERSION,
    CommittedProduct,
    GpuType,
    Proof,
    ProofFormat,
    TileShape,
    WeightTree,
)
from .target import Target

__all__ = [
    "GPU_FORMAT",
    "GPU_TILE",
    "PROOF_FORMAT_VERSION",
    "WEIGHTS_KEYS_PER_JOB",
    "WeightTree",
    "CommittedProduct",
    "EncodedMatrix",
    "GpuType",
    "JobHeader",
    "JobMessage",
    "PluginCall",
    "Proof",
    "ProofFormat",
    "RandomBytes",
    "Target",
    "TileShape",
    "WeightsKey",
]
