"""A copy of a checkpoint with one weight changed in every declared matrix.

Served by vLLM, it does the same work as the original, but every proof's
weight matrix differs from the declared one. The change negates the largest
value of each matrix's first row, which the plugin's 8-bit encoding always
keeps: a smaller change could round away. It needs PyTorch to read the
checkpoint's bf16 tensors, so run it with the upstream venv's Python.
"""

import shutil
from pathlib import Path

from safetensors import safe_open

from ..setup.declared_weights import DeclaredWeights


def write(src: Path, dst: Path) -> int:
    """Writes the copy to dst, and returns the number of matrices changed."""
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    changed = 0
    for f in sorted(src.iterdir()):
        if f.suffix != ".safetensors":
            if f.is_file():
                shutil.copy2(f, dst / f.name)
            continue
        with safe_open(str(f), framework="pt") as h:
            metadata = h.metadata()
            declared = [n for n in h.keys() if DeclaredWeights.declares(n, h.get_slice(n))]
        tensors = load_file(str(f))
        for name in declared:
            row = tensors[name][0]
            largest = row.abs().argmax()
            row[largest] = -row[largest] if row[largest] else 1.0
            changed += 1
        save_file(tensors, str(dst / f.name), metadata=metadata)
    return changed
