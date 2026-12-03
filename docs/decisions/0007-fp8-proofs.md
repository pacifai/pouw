# 0007: fp8 proofs in one fixed format

**Status:** accepted

## Context

Upstream's fp8 plugin serves a bf16 checkpoint. It encodes each weight matrix
as 8-bit codes with one bf16 scale per eight values, and proves every linear
layer whose shape it supports. An fp8 proof states how its tile was computed:
the GPU type whose arithmetic the verify function replays, the tile's size,
the noise rank, and the Merkle leaf sizes. The prover writes all of these, and
upstream's verify function follows them.

A tile wins when its hash is at most the target times the tile's
multiply-adds: its rows times its columns times the inner dimension `k`.

## Decision

- The verifier accepts one format: an H100, a tile of 4 rows by 64 columns,
  noise rank 32, and 1,024-byte Merkle leaves, which is what the plugin
  produces on an H100. It rejects any other format, and proofs from
  mixture-of-experts layers, before calling upstream's verify function.
- The verifier declares the bf16 matrices of the checkpoint's transformer
  layers, encoded with upstream's own encoder and fused as vLLM holds them. A
  proof passes only if both of its weight roots, for the codes and for the
  scales, equal a declared matrix's roots under the proof's weights key. The
  verifier computes those roots once for each weights key and matrix shape.
- Each accepted proof stands for the hash space divided by the target, in
  multiply-adds: a tile's multiply-adds divided by its chance to win.

## Evidence

From `tests/` in Docker, on a CPU, and from the H100 session of 2026-12-03
(Llama 3.1 8B, in `runs/h100-fp8-2026-12-03`).

- On the H100, all 172 proofs of the honest run matched a declared matrix, in
  all four projections, so the verifier's encoding and fused row order equal
  the plugin's. With one weight changed in each of 224 served matrices, all 47
  proofs failed the declared-weights check.
- The honest run's proofs came from the projections in proportion to their
  multiply-adds.
- Qwen 2.5 7B and Mistral 7B v0.3 ran with no change to the verifier: 103 of
  103 and 114 of 114 proofs passed.

- The verifier's roots equal upstream's own tree roots for six matrix shapes
  (`test_encoding.py`).
- Proofs that upstream's verify function accepts as a B200's, or with a 4 by
  128 tile, are rejected (`test_verifier.py`).
- One changed code, or one changed scale, in a declared matrix gets the proof
  rejected (`test_verifier.py`).
- Of 256 fixed tiles, the share that wins matches the target's chance to win
  within three standard deviations (`test_verifier.py`).

## Consequences

- The declared model is the encoded one. Two bf16 checkpoints with the same
  codes and scales are the same model to the verifier, and to the GPU, whose
  products use values derived only from the codes and scales. In a measured
  sample, such checkpoints differ by less than one encoding step, under 0.5%
  of a matrix's norm.
- A proof binds the one matrix it names. Tensors the plugin doesn't prove,
  such as embeddings, normalization weights, and biases, and layers the
  prover tells the plugin to skip, can differ from the declared checkpoint
  with no effect on any proof. Any declared matrix earns the same credit, so
  proofs alone don't show that the prover holds the others.
- The verifier holds the encoded weights in memory, 1.25 bytes per weight:
  about 8 GiB for Llama 3.1 8B, by extrapolation from one matrix, which took
  0.65 s to encode per 59 million weights and hashed at 4 GiB per second on
  ten cores.
- The plugin sends only the winning tiles that pass upstream's acceptance
  rule, so the sum of accepted proofs' work is a lower bound on the work done.
  On the H100 it dropped 7 of 521 winning tiles.
- A proof costs the GPU about 0.4 s of serving and the verifier about 0.2 s,
  measured on the H100's host. The default win probability, 1e-9, keeps a
  fully loaded H100 near one proof in four seconds.
- A proof from a B200 fails until the verifier accepts its format.

## Alternatives considered

- Accept any format upstream's verify function accepts, and credit each proof
  by its own tile. Rejected: the GPU type changes the acceptance rules, and
  the prover would choose them.
- Have each job's random value pick the matrices that count, so that a
  prover has to hold all of them. Open: it lowers the honest yield by the
  share picked, and the target would ease to match.
- Reimplement the encoder in NumPy, to keep PyTorch out of the verifier.
  Rejected while upstream's encoder is fast enough: a second encoder could
  drift from the plugin's.
