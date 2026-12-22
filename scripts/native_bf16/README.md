# Can native BF16 replay count as fresh work?

The [H100 A/B/C benchmark](HOPPER.md) separately measures the cost and
bitwise effects of recording intermediate accumulators on the GPU.
The [attested inference plan](ATTESTED_PLAN.md) includes offline schedule
checks and the historical BF16 throughput reference for a proposed H100 test.
The [rank-32 benchmark](RANK32.md) changes both operands and measures
the accuracy and time cost of adding and correcting noise with hashing off.
The [arithmetic results](ARITHMETIC_RESULTS.md) explain which assumptions
give lower bounds on products, binary combinations and scalar producers
for complete transcripts. They include Lean proofs and checks on the
two sample weight matrices.
The [overlapping-input study](OVERLAPPING_INPUTS.md) derives counts
without requiring monotone arithmetic or disjoint inputs. The results
depend on independently stated conditions on the evaluator.
The [weight-only bounds](WEIGHT_ONLY.md) give the smaller guarantees
available without inspecting the graph and explain the role of sampling
seeds and commitment nonces.
The [verifier randomness study](VERIFIER_RANDOMNESS.md) defines a
worst-case work claim across adaptive sessions. It includes an
[exactness theorem](EXACT_INPUTS.md) for separate BF16 operand encodings.
The [reversible accumulator study](REVERSIBLE_ACCUMULATORS.md)
changes live FP32 states in a single reference pass by rescaling the
states and BF16 activations together. It proves exact recovery on a
bounded domain and explains why the resulting evidence earns zero
fresh-work credit.
The [history experiment](HISTORY_STATE.md) adds a 32-bit word per
output entry and uses earlier checkpoints to change later arithmetic.
It gives a conditional lower bound on reads of an existing trace.
The [individual product study](INDIVIDUAL_PRODUCTS.md) changes BF16
fraction bits, compares correction before and after accumulation, and
proves restrictions on decoding grouped products.

**Keep native BF16 for exact outputs. Give this replay zero fresh-work credit.**
The same input, weight and output bytes can describe two identical requests.
A fresh challenge dates the response to the challenge. It says nothing about
when the matrix product was evaluated, which device evaluated it, or how
many multiply-adds it took. This distinction matters even if an independent
proof establishes every output bit for arbitrary operands.

## Local results

Two runs produced identical reports on an arm64 CPU with PyTorch 2.6.0 and
six threads. All 12 cases matched the original BF16 linear call bit for bit
in three comparisons. We recorded another full call, replayed each tile
(a rectangle of up to 4 rows by 64 columns) separately, and replayed each
row separately. The tile size follows the
[full-coverage verifier](https://github.com/pacifai/pouw/blob/5c5616b35edcd0eb9ddeccb1b206f8fce5d247db/docs/decisions/0007-fp8-proofs.md).

| Product | Rows per call | Output values | Tiles | Tiles with any changed bit |
|---|---|---:|---:|---:|
| Llama layer 0 attention output projection | 1, 16, 24, 128 | 692,224 | 2,752 | 0 |
| Llama layer 20 fused query, key and value projection | 1, 16, 24, 128 | 1,038,336 | 4,128 | 0 |
| Synthetic query × key and probability × value | 1, 128 | 1,073,280 | 4,290 | 0 |
| Total | | 2,803,840 | 11,170 | 0 |

The projections use real sample weights and synthetic inputs. The attention
cases use one synthetic head of width 128 over 8,192 positions. We evaluate
the full score matrix and apply the causal mask before softmax. The JSON
field `dense_macs` counts the full rectangles, including masked positions.
The one-row cases exercise decode shapes only. These measurements do not
cover fused attention, the vocabulary head, generated tokens or H100 kernels.

### Why a simple additive mask changes the answer

Take scalar input and weight 1. Adding 1/256 to the input rounds back to 1
in BF16 under round-to-nearest-even. Subtracting 1/256 after the product
then returns 255/256. Even an exact correction cannot restore the lost bit
by subtracting the intended offset alone.

For the two projections we added the same alternating +1/256, −1/256 row
to every input row and rounded the shifted inputs to BF16. We subtracted
the offset times the weights in FP32, then rounded the result to BF16.
We also measured an unshifted FP32 product rounded to BF16.

| Arithmetic | Values differing from native BF16 out of 1,730,560 |
|---|---:|
| Unshifted FP32 product | 644 (0.037%) |
| Shifted inputs, BF16 product output before correction | 926,711 (53.55%) |
| Shifted inputs, FP32 product output before correction | 855,587 (49.44%) |

The last two rows are arithmetic controls. These rates have no interpretation
as token error rates or measurements of the upstream FP8 protocol. A new BF16
design would need its own argument for exactness and for fresh work.

## What the check establishes

The offline reference repeats the full multiplication. Each record binds
the session, operation index, operation name, runtime label and SHA-256
fingerprints of the shapes and raw BF16 input, weight and output bits.
The checker compares a digest tagged with a single-use random challenge
and separately compares the output bits directly. The tag is public and
provides no authentication of the sender. The test suite shows that a new
tag can describe an unchanged record. Zero and repeated inputs receive
the same zero credit as every other case.

For an inference proof to supply the reference, both systems would need
to agree on the arithmetic and bind the same ordered operations, tensors,
model, token positions, attention mask and cache state. A session identifier
alone cannot establish this. [FlashProve](https://www.anthropic.com/research/progress-on-flashprove)
checks a score from a separate prefill over known tokens and uses its own
BF16 rounding. Its current statement cannot replace the reference here.

The existing [BF16 shadow mode](https://github.com/pacifai/pouw/blob/5c5616b35edcd0eb9ddeccb1b206f8fce5d247db/packed_attention/FULL_COVERAGE.md#match-native-bf16-outputs)
keeps the native outputs and runs a separate FP8 product. Only that
additional work can earn FP8 credit. Moving the challenge into a record
of native values does not transfer the FP8 work assumption to BF16.

For capacity accounting with unchanged arithmetic, one option is to trust
an audited serving runtime on an isolated GPU. Verify the guest, application
and GPU together, bind a receipt key to that deployment, and issue a receipt
only after the approved fixed-work kernel has completed for the assigned
request. Require one-time slots across restarts and derive the allowed work
from the approved schedule, excluding padding and skipped regions. This would
count scheduled work under explicit trust in the runtime and hardware.
[GPU attestation alone](https://docs.nvidia.com/confidential-computing/virtual-machines/threat-model)
does not approve the workload. Accounting for spare capacity would still
require independent enforcement or measurement. This study implements
neither hardware attestation nor a production proof verifier.

## Run locally

Use Python 3.13 with PyTorch 2.6.0, NumPy 2.2.3, safetensors 0.5.2 and
pytest 8.3.4 to match the local environment. Supply the BF16 sample from
the [full-coverage checkout](https://github.com/pacifai/pouw/tree/5c5616b35edcd0eb9ddeccb1b206f8fce5d247db).
The default sample on this branch uses a different weight format.
To fetch a BF16 sample, set `FULL_COVERAGE` to that checkout's directory
and run the following from this branch.

```bash
PYTHONPATH="$FULL_COVERAGE/src" python - <<'PY'
from pathlib import Path
from pouw.setup.checkpoint_download import save

names = ["model.layers.0.self_attn.o_proj.weight"]
names.extend(f"model.layers.20.self_attn.{p}_proj.weight" for p in "qkv")
save(Path("data/native.safetensors"), names, repo="unsloth/Meta-Llama-3.1-8B-Instruct")
PY
```

The download follows the model repository's current revision. Check the
reported file SHA-256 against the local sample used above,
`a1ef3ede190084d14d5d96d90bea631fb5def9bfb922d4585f58359d9621789a`.

```bash
python -m pytest -q scripts/native_bf16
mkdir -p runs
python scripts/native_bf16/study.py data/native.safetensors --device cpu > runs/native-bf16.json
```

Use `--device cuda` to run on a GPU that supports BF16. The script fails
if unavailable. Compare the recorded input and weight fingerprints before
comparing outputs across devices. The runtime label is descriptive only.
Host copies, repeated calls and hashing make this unsuitable for timing
serving overhead.
