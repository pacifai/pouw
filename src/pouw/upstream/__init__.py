"""Upstream's proof library, pearl_mining, in the protocol's terms. Only this package imports it.

Upstream built its proofs for a blockchain, so its names come from mining. A
job is a block header, the job request and the proof submission are mining
calls, a proof's format is a certificate version, and the target sits in the
header's nbits field. The rest of pouw sees a job, a proof, a target, and a
tile's chance to win.
"""

from .calls import JobMessage, PluginCall
from .job_header import JobHeader
from .proofs import GPU_TILE, PROOF_FORMAT_VERSION, CommittedProduct, Proof, TileShape, matrix_root
from .target import Target

__all__ = [
    "GPU_TILE",
    "PROOF_FORMAT_VERSION",
    "CommittedProduct",
    "JobHeader",
    "JobMessage",
    "PluginCall",
    "Proof",
    "Target",
    "TileShape",
    "matrix_root",
]
