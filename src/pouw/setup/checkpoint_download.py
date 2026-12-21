"""The checkpoint the config file names, and the download of single tensors from it with HTTP range requests."""

from __future__ import annotations

import json
import struct
import tomllib
import urllib.request
from dataclasses import dataclass, fields
from pathlib import Path

from .protocol_settings import MODEL_TABLE

# Meta's meta-llama/Llama-3.1-8B-Instruct needs an approved Hugging Face account.
# This copy needs none, and its four weight files have the same SHA-256 hashes.
MODEL_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
MODEL_REVISION = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
HEADER_LEN_BYTES = 8


@dataclass(frozen=True)
class Checkpoint:
    """A Hugging Face repository at one commit, from the config file's [model] table."""

    repo: str = MODEL_REPO
    revision: str = MODEL_REVISION

    @classmethod
    def load(cls, path: Path | None) -> Checkpoint:
        table = {} if path is None else tomllib.loads(path.read_text()).get(MODEL_TABLE, {})
        if not isinstance(table, dict):
            raise ValueError(f"{path}: [{MODEL_TABLE}] must be a table")
        known = [f.name for f in fields(cls)]
        unknown = sorted(set(table) - set(known))
        if unknown:
            raise ValueError(f"{path}: unknown [{MODEL_TABLE}] keys {', '.join(unknown)}; known: {', '.join(known)}")
        if not all(isinstance(value, str) and value for value in table.values()):
            raise ValueError(f"{path}: every [{MODEL_TABLE}] key takes a string")
        return cls(**table)


@dataclass(frozen=True)
class Tensor:
    """A tensor as a safetensors file stores it, so a bf16 tensor keeps its type."""

    dtype: str
    shape: list[int]
    data: bytes


def _get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def fetch(checkpoint: Checkpoint, names: list[str]) -> dict[str, Tensor]:
    base = f"https://huggingface.co/{checkpoint.repo}/resolve/{checkpoint.revision}/"
    with urllib.request.urlopen(base + "model.safetensors.index.json") as r:
        shard_of = json.load(r)["weight_map"]
    out = {}
    for name in names:
        url = base + shard_of[name]
        header_len = struct.unpack("<Q", _get(url, 0, HEADER_LEN_BYTES - 1))[0]
        data_start = HEADER_LEN_BYTES + header_len
        info = json.loads(_get(url, HEADER_LEN_BYTES, data_start - 1))[name]
        start, end = info["data_offsets"]
        out[name] = Tensor(info["dtype"], info["shape"], _get(url, data_start + start, data_start + end - 1))
        print(f"{name}: {info['dtype']} {info['shape']}")
    return out


def save(out: Path, names: list[str], checkpoint: Checkpoint) -> None:
    """Writes the tensors to one safetensors file: a length, a JSON header, then each tensor's bytes."""
    tensors = fetch(checkpoint, names)
    header, offset = {}, 0
    for name, t in tensors.items():
        header[name] = {"dtype": t.dtype, "shape": t.shape, "data_offsets": [offset, offset + len(t.data)]}
        offset += len(t.data)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % HEADER_LEN_BYTES)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<Q", len(encoded)) + encoded)
        for t in tensors.values():
            f.write(t.data)
