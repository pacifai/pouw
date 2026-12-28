# 0003: The Merkle roots of every declared weight matrix are checked

**Status:** accepted

## Context

An opened tile shows 64 rows of the weight matrix `B`. Checking those alone
would let a prover change the others.

## Decision

Each claim carries the Merkle roots of the whole of `B`, for its 8-bit codes
and for its scales. The verifier computes the same roots for every declared
matrix of that shape, once for each weights key, and accepts a claim only if
its roots equal one matrix's.

## Evidence

- `tests/test_check.py`, under line 2: one changed code or one changed scale
  is refused.
- `tests/test_real_weights.py`: one changed code of 16.8 million in a real
  Llama matrix is refused. CI runs it.
- On an H100 on 2026-12-03, vLLM served a model with one weight changed in
  each of 224 matrices. All 47 of its tiles were refused, and all 172 of the
  unchanged model's matched a declared matrix.

## Consequences

- The check covers every value of each matrix that a claim names. It says
  nothing of tensors that no claim names, such as embeddings.
- The verifier hashes the declared weights once for each weights key.
