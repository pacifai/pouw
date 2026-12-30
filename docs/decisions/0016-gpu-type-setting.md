# 0016: The type of the GPUs is a setting

**Status:** accepted

## Context

Upstream adds noise to dense layers on a B200 and a B300 too, with a kernel of
its own. `patches/0015` lets that kernel write every tile's hash, as `0009`
does for an H100's.

A B200 computes other hashes than an H100 from the same matrices. It rounds the
sums of a multiplication differently, and upstream gives it noise half as
large. An opened tile names the GPU type, and upstream's library repeats that
type's arithmetic. A B300 repeats a B200's.

## Decision

A verifier accepts the tiles of one type of GPU, which the setting `gpu_type`
names, `"H100"` or `"B200"`. The default stays an H100. The rest of the format
is as in [record 0007](0007-one-tile-format.md): the B200's kernel takes tiles
of 4 by 64 for every matrix that the H100's does.

## Alternatives considered

- Accept both. The verifier would then follow what the prover writes, and a
  prover could pick the type whose noise suits it. Whether one is cheaper to
  compute without the GPU it names is untested.
- Put the type in each claim. A server's GPUs are all of one type, so it would
  say the same every time.

## Evidence

- `tests/test_check.py`: a verifier set to a B200 credits its tiles, and
  refuses an H100's.
- `tests/test_b200_kernel.py`: the changed kernel function, run on a CPU with
  stand-ins, writes each tile's hash once and in its place, for every shape of
  block that the plugin picks for Llama 3.1 8B.
- No GPU has run it yet. `scripts/layer_gpu_test.py` compares a GPU's hashes
  with the verifier's.

## Consequences

- One verifier can't check a mix of H100s and B200s. It takes one for each.
- The hashes of expert layers, which upstream adds noise to on a B200 alone,
  are on the branch `moe-tiles`.
