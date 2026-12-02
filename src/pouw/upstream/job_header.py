"""A job as upstream reads it: a block header that carries the verifier's random value.

Upstream seeds every noise value and tile hash from the header. The random
value fills the previous-block-hash field. With GPU attribution on, the
Merkle-root field holds a hash of the GPU's ID, so a proof made under one
GPU's job can't pass as another's.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from blake3 import blake3
from pearl_mining import IncompleteBlockHeader

HEADER_VERSION = 1
RANDOM_VALUE_BYTES = 32
GPU_ID_DOMAIN = b"pouw gpu id"


@dataclass(frozen=True)
class JobHeader:
    raw: bytes

    @classmethod
    def new(cls, target_bits: int, issued_at: float, gpu_id: str | None = None) -> JobHeader:
        header = IncompleteBlockHeader(
            version=HEADER_VERSION,
            prev_block=os.urandom(RANDOM_VALUE_BYTES),
            merkle_root=cls.gpu_id_hash(gpu_id),
            timestamp=int(issued_at),
            nbits=target_bits,
        )
        return cls(bytes(header.to_bytes()))

    @staticmethod
    def gpu_id_hash(gpu_id: str | None) -> bytes:
        if gpu_id is None:
            return bytes(32)
        return blake3(GPU_ID_DOMAIN + gpu_id.encode("utf-8")).digest()

    @property
    def random_value(self) -> bytes:
        return bytes(self.upstream().prev_block)

    @property
    def attributed_gpu(self) -> bytes:
        """The hash of the GPU ID the job was issued to, or zeros for the shared job."""
        return bytes(self.upstream().merkle_root)

    def upstream(self) -> IncompleteBlockHeader:
        return IncompleteBlockHeader.from_bytes(self.raw)
