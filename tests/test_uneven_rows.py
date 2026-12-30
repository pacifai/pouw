"""Patch 0014, for a row of activations that one very large value dominates.

The rule is a few GPU instructions, which the test reads and carries out one by one.
"""

import importlib
import re
import struct
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

KERNELS = Path("/opt/upstream/miner/pearl-gemm/src/pearl_gemm")

pytestmark = pytest.mark.skipif(not KERNELS.exists(), reason="upstream's sources are only in the test image")


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def value(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def e4m3x2(high, low):
    """Two values rounded to the 8-bit format, packed in 16 bits."""
    high, low = (torch.tensor(value(b)).to(torch.float8_e4m3fn).view(torch.uint8).item() for b in (high, low))
    return high << 8 | low


INSTRUCTIONS = {
    "mov.b32": lambda a: a,
    "mul.rn.f32": lambda a, b: bits(value(a) * value(b)),
    "setp.lt.f32": lambda a, b: value(a) < value(b),
    "selp.f32": lambda a, b, p: a if p else b,
    "cvt.rn.satfinite.e4m3x2.f32": e4m3x2,
    "cvt.u32.u16": lambda a: a,
    "and.b32": lambda a, b: a & b,
    "or.b32": lambda a, b: a | b,
    "shl.b32": lambda a, b: a << b,
    "bfe.u32": lambda a, start, length: a >> start & (1 << length) - 1,
    "max.u32": max,
    "sub.u32": lambda a, b: a - b,
    "mul.lo.u32": lambda a, b: a * b,
}


def carry_out(program, _, *inputs):
    registers = {f"${i}": bits(x) for i, x in enumerate(inputs, 1)}

    def read(operand):
        if operand in registers:
            return registers[operand]
        return int(operand[2:], 16) if operand.startswith("0f") else int(operand, 0)

    for line in filter(None, (line.strip() for line in re.sub(r"[{}]", "", program).split(";"))):
        name, _, operands = line.partition(" ")
        if name != ".reg":
            out, *operands = operands.replace(" ", "").split(",")
            registers[out] = INSTRUCTIONS[name](*map(read, operands)) & 0xFFFFFFFF
    return registers["$0"]


@pytest.fixture
def strip_state(monkeypatch):
    """The kernel's rule for a row's small codes, run here. It gives the bound under which a code is replaced, and
    the code that replaces it."""

    class Compiler(ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return lambda *_, **__: None

    cutlass, ptx = Compiler("cutlass"), Compiler("pearl_gemm._utils._ptx")
    cutlass.Float32, cutlass.cute, ptx.asm_u32 = float, Compiler("cutlass.cute"), carry_out
    # The packages without their __init__, which loads every kernel.
    for name in ("", "._utils", ".noisy_quant", ".tensor_hash_plus_stats"):
        package = ModuleType(f"pearl_gemm{name}")
        package.__path__ = [str(KERNELS / name[1:])]
        monkeypatch.setitem(sys.modules, package.__name__, package)
    stubs = cutlass, cutlass.cute, ptx, Compiler("pearl_gemm.tensor_hash_plus_stats._blake3_ops")
    for module in stubs:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for name in ("noisy_quant._quantization_ops", "protocol_constants"):
        monkeypatch.delitem(sys.modules, f"pearl_gemm.{name}", raising=False)
    ops = importlib.import_module("pearl_gemm.noisy_quant._quantization_ops")

    def state(s):
        packed = ops._strip_state(1.0, s, (0.105, 0.105))
        return packed & 0x7F, packed >> 16 & 0x7F

    yield state
    for name in ("noisy_quant._quantization_ops", "protocol_constants"):
        sys.modules.pop(f"pearl_gemm.{name}", None)


def decoded(code):
    return torch.tensor(code, dtype=torch.uint8).view(torch.float8_e4m3fn).float().item()


@pytest.mark.parametrize("s", [3.6, 3.9921875])
def test_small_codes_of_a_very_uneven_row_stay_small(strip_state, s):
    bound, code = strip_state(s)
    # The largest that a replaced code can be, with every bit of its mantissa set.
    assert 0 < decoded(code | 7) < decoded(bound) < s


@pytest.mark.parametrize("s, exponent", [(4.0, 0), (7.9, 0), (8.0, 1), (43.0, 3), (159.0, 5)])
def test_other_rows_keep_upstreams_rule(strip_state, s, exponent):
    bound, code = strip_state(s)
    assert code == exponent << 3 | 1 and decoded(bound) == pytest.approx(0.105 * s, rel=1 / 16)
