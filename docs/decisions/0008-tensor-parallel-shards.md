# 0008: A declared shard for each tensor-parallel GPU

**Status:** accepted

## Context

A model larger than one GPU's memory is served with tensor parallelism: vLLM
gives each GPU a shard of every weight matrix, and the GPUs combine their
results. Upstream's fp8 plugin encodes and commits each GPU's shard on its
own, so a proof's weight roots are a shard's roots, and they match no whole
matrix.

vLLM cuts a matrix one of two ways. The query, key, and value projections
and the gate and up projections are cut along their outputs: each GPU takes
an equal run of rows from every part, and stacks them as it stacks the whole
parts. The attention output and down projections are cut along their inputs:
each GPU takes an equal run of columns.

## Decision

`tensor_parallel` in the settings file gives the number of GPUs. The verifier
then declares each GPU's shard of every matrix, cut and fused as vLLM does,
in place of the whole matrix, and a verdict names the shard its proof used.
A cut along the inputs starts on a block of eight codes, so the verifier
slices the encoded matrix and doesn't encode again.

## Evidence

- In `tests/test_weights.py`, with 2 and 4 GPUs, each declared shard equals
  the encoding of the shard cut from the bf16 weights.
- In `tests/test_verifier.py`, a proof from a shard is accepted and names it,
  and a proof from the whole matrix is rejected.
- On two H100s on 2026-12-03, vLLM served Llama 3.1 8B split across both.
  The verifier declared 256 shards, and all 110 proofs passed, from all four
  projections.

## Consequences

- Which projections are cut along their inputs is a list in
  `src/pouw/setup/declared_weights.py`, with Llama's two. Another
  architecture may need its own.
- The verifier doesn't tie a shard to a GPU. Any GPU's proof may name any
  shard.
- A matrix whose size doesn't divide by the number of GPUs stops the verifier
  at startup.
