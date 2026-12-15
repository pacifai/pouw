# 0011: Omit known weight bytes from proof transport

**Status** — Opt-in GPU transport prototype for dynamic submissions. CPU and serving measurements are complete.

## Problem

The verifier already holds each declared weight matrix in the exact encoded
form the prover commits. A proof nevertheless sends the opened weight bytes
again, with 64 weight rows for every four activation rows. This transport repeats
data the verifier can supply locally.

## Design

`KnownWeightsProof.encode(proof)` returns a versioned transport string for the
existing `plain_proof` field. It omits only the weight-side leaf payloads from
both the codes and scales. It retains the roots, ordered row and leaf indices,
authentication paths, activation witnesses, parameters, and ancestor headers.

The verifier decodes a temporary proof with zero-filled weight leaves to read
its metadata. That temporary proof is never verified or credited. It first
checks the fixed GPU format, listed weights key, declared shape, and both
weight roots. The matched matrix supplies the omitted bytes. The resulting
ordinary proof goes through the existing verifier, including noise generation,
policy checks, floating-point tile replay, and the hash check.

The dynamic transport preserves replay identity and work credit. Honest
canonical proofs must reconstruct byte for byte. Malformed retained paths
and activation data remain malformed after reconstruction. Restoration reads
the referenced 1024-byte leaves directly from the encoded matrix, padding the
last leaf as the ordinary commitment does. Declared-root lookup uses the existing bounded cache.
The first lookup in a weights epoch still hashes the declared matrices.

[Committed tiles](0009-committed-tiles.md) have their own compact opening
format. The commitment digest determines the picks. For each distinct pick,
the CPU prover sends `Proof.encode_without_weight_rows()` in the
`proof_without_weight_rows` field of `openTile`. The verifier rebuilds the
weight planes from the declared matrix's cached tree at the picked rows.
The prefixed dynamic transport is invalid in this field. Repeated draws of
the same tile require one opening and retain their draw count.

## Security scope

This is an encoding change. It adds no hardness assumption and removes none of
the assumptions needed to interpret an accepted tile as fresh computational
work. In particular, it does not establish resistance to matrices with planted
shortcuts, preprocessing, or amortized attacks. Those remain questions about
the underlying primitive and its work-accounting argument.

The codec is tied to the pinned upstream V4 serialization and 1024-byte leaves.
It bounds decoding and reconstruction and rejects unsupported layouts. An
upstream format change requires reviewing this codec and its round-trip tests.
The network parser still needs an audit.

## Measurement and limits

`scripts/benchmark_known_weights.py` reports transmitted proof sizes, one-time
input encoding and commitments, and per-proof codec timings. It also checks
byte-identical restoration. An example command inside the test image follows.

```sh
python scripts/benchmark_known_weights.py --shape 2048,4096,4096 --verify
```

The benchmark used synthetic weights in full-size Llama projection shapes,
2048 activation rows, and 30 iterations on a local ARM64 CPU container.

| Weight shape (n, k) | Full wire bytes | Compact wire bytes | Full decode | Compact decode and restore |
|---|---:|---:|---:|---:|
| (6144, 4096) | 474872 | 34569 | 0.297 ms | 1.713 ms |
| (4096, 4096) | 474788 | 34485 | 0.265 ms | 1.680 ms |
| (28672, 4096) | 475044 | 34741 | 0.264 ms | 1.641 ms |
| (4096, 14336) | 1653624 | 112521 | 2.494 ms | 5.288 ms |

Times are medians. Wire sizes include base64 and the compact transport prefix,
but exclude the surrounding JSON-RPC envelope. All seven tested shapes,
including three smaller cases, restored byte-identical proofs and returned the
same admissible upstream tile hash. For the full-size shapes, the wire saving
is 92.7–93.2%. The Python prototype adds decoding work.

The initial codec snapshot passed 154 Docker tests, with four skipped tests
that need external checkpoint files. Tests cover restoration, retained-byte
tampering, malformed inputs, expiry, tensor-parallel shards, and replay across
dynamic transport formats. A separate regression checks the native committed
opening, rejection of the wrong encoding or picked tile, and duplicate accounting.
The later integrated experiment passed 240 tests with the same four fixture
skips. [0012](0012-serving-ab.md) records the serving measurements.

The prototype first builds a full proof and then strips its weight bytes. It
does not yet avoid that prover-side construction or serialization. It also
leaves the verifier's floating-point replay cost unchanged. CPU codec
measurements alone do not establish a GPU serving speedup.

Patch 0007 adds an opt-in submission path selected by
`MINER_COMPACT_KNOWN_WEIGHTS=true`, with the ordinary transport as the default.
The GPU serving comparison in [0012](0012-serving-ab.md) measured approximately
93% smaller proof payloads but no consistent serving-speed improvement.
The verifier used a local Unix socket. This does not establish the effect on
a bandwidth-limited remote connection. Constructing the compact wire format
directly could avoid some prototype encoding work, but has not been measured.
