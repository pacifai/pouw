"""The weights of a checkpoint published in 8 bits, as the plugin reads them before it quantizes them its own way.

Such a checkpoint holds an fp8 matrix, and one float32 scale for each block of
128 x 128 values. The plugin multiplies the two and rounds to bf16. On a B200,
a server that uses the DeepGEMM kernels first quantizes each block again with a
scale that is a power of two, which rounds some values once more.
"""

from __future__ import annotations

import torch

# The only block size whose expert layers the plugin adds noise to.
BLOCK = 128
FP8_MAX = 448.0
# vLLM's floor for a block's largest value.
SMALLEST_MAXIMUM = 1e-4


def decode(codes: torch.Tensor, scales: torch.Tensor, power_of_two_scales: bool) -> torch.Tensor:
    """The bf16 matrix that an fp8 matrix and its scales stand for. Raises ValueError for scales that don't fit it."""
    blocks = tuple(-(-size // BLOCK) for size in codes.shape)
    if tuple(scales.shape) != blocks or scales.dtype != torch.float32:
        raise ValueError(f"a {tuple(codes.shape)} fp8 matrix takes {blocks} float32 scales, not {tuple(scales.shape)}")
    if power_of_two_scales:
        codes, scales = _with_power_of_two_scales(codes, scales)
    return (codes.to(torch.float32) * _spread(scales, codes.shape)).to(torch.bfloat16)


def _with_power_of_two_scales(codes: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The matrix quantized again as vLLM does for DeepGEMM: each block by the next power of two that holds it."""
    values = codes.to(torch.float32) * _spread(scales, codes.shape)
    # Zeros fill up a partial block, and don't change its largest value.
    rows, cols = codes.shape
    padded = torch.nn.functional.pad(values.abs(), (0, -cols % BLOCK, 0, -rows % BLOCK))
    largest = padded.view(scales.shape[0], BLOCK, scales.shape[1], BLOCK).amax(dim=(1, 3)).clamp(SMALLEST_MAXIMUM)
    scales = torch.exp2(torch.ceil(torch.log2(largest * (1.0 / FP8_MAX))))
    return (values * torch.reciprocal(_spread(scales, codes.shape))).to(torch.float8_e4m3fn), scales


def _spread(scales: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Each block's scale at each of its values."""
    rows, cols = shape
    return scales.repeat_interleave(BLOCK, 0)[:rows].repeat_interleave(BLOCK, 1)[:, :cols]
