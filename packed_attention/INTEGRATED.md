# Batch-16 prefill on Hopper

This local diagnostic compares native Hugging Face BF16 prefill against an
explicit forward pass through Pearl kernels. Both arms use the same 16 prompts
of 128 tokens, all 32 Llama 3.1 8B Instruct layers and all 128,256 logits at
each position. The checkpoint revision is
`a2856192dd7c25b842431f39c179a6c2c2f627d1`.

## What counts

One multiply-add counts as one MAC. The reference workload counts the
lower triangle of both attention products, including the diagonal.

| Model operation | Useful MACs per batch | Local checks |
|---|---:|---|
| QKV, attention output, gate, up and down projections | 14,293,651,161,088 | 128 fused launches, one opening each |
| Full vocabulary head | 1,075,889,307,648 | 8 chunks, one opening each |
| Query times key (QK) | 17,314,086,912 | 98,304 tiles |
| Probability times value (PV) | 17,314,086,912 | 131,072 tiles |
| Total | 15,404,168,642,560 | Exact ordered launch manifest |

A tile is the group of output entries covered by one proof hash. The packed
kernel combines eight groups of heads. It authenticates their aggregate and
uses the corrected group results in the model. The aggregate alone does not
prove what was fed to each head. The experiment assumes trusted local
capture. Remote acceptance and proof transport are outside its scope.

QK uses centering, folded rotations and a causal tile grid. PV rotates
probabilities and transposed values with the same orthogonal matrix along the
token dimension. PV columns are value channels, so every output tile is
required. The benchmark gives no extra credit for masked work, basis changes
or corrections. Normalization, softmax and other non-matrix operations count
toward latency only.

Each dense call uses a private signal and the upstream kernel with hit
recording enabled. A fixed diagnostic job makes hits frequent for this
experiment. A missing or misattributed snapshot aborts the run. The CPU
verifies one winning opening per dense launch on each measured forward. It
replays every required attention tile on the first protected pass. Each
timed repeat must reproduce the audited input keys, attention hashes and
logits. Any rejection prevents a successful result. The diagnostic continues
counting other rejections so a failure identifies the affected operations.
A complete routing fraction says every
model matrix multiplication went through this path. It does not establish
that all dense tiles pass the eligibility policy.

## Variants

The original dense kernel assigns one warp to copy a winning activation.
The retained variant keeps the original code and scale tensors alive for
each call. It requires a matching hit header, takes the host copy from the
owned tensors and checks the same proof. An extra host timing includes
this transfer. The first retained test used blocking transfers. The current
implementation queues the copies into pinned host buffers and synchronizes
before handing them to the CPU.

The rotated variant applies a fixed signed Walsh transform to each side of
every dense product. The weight side runs once at setup. For width 4,096 it
uses a single block. For width 14,336 it uses seven 2,048-wide blocks. The
two normalization factors multiply to the reciprocal block width, so the
matrix product is unchanged in exact arithmetic. The commitments are to the
transformed weights. A serving verifier would have to reproduce and register
these exact weight representations.

The balanced PV variant multiplies each probability column by a power of two
near the root mean square of the corresponding value vector. It divides
that value vector by the same number before rotating along time. All four
query heads in each group use the same scaling. No token or channel is
dropped. The scaling and the dense rotation do not change the verifier's
eligibility thresholds.

## Reading the measurements

The run alternates which arm runs first. It reports median paired overhead
from input IDs through synchronized logits, including on-device proof
snapshots. Another measurement includes collecting dense snapshots on the
host. Weight preparation, graph capture and CPU replay are separate. This
is a fixed-job benchmark with no serving queue or decode.

Changing only future values can perturb earlier predictions through
rounding and data-dependent noise. On the deterministic synthetic CPU case,
changing the last 64 values changed the first 64 PV outputs by 0% for native
BF16, 0.35% for rotated BF16 and 8.19% for recovered FP8, measured as the
norm of the difference divided by the native prefix norm. These are
activation changes. The full-model diagnostic checks the predictions after
three changes. It swaps the last 64 tokens across prompts, changes the final
token in every prompt and replaces a single prompt while leaving the other
15 unchanged. Each comparison uses only positions where every token visible
to that query is unchanged. Read last-position accuracy separately from the
teacher-forced results.

The native BF16 model and the integrated path both run all three checks.
The dense-only control uses proof-enabled projections and ordinary explicit
BF16 attention on the folded queries and keys. Two other controls keep the
linear layers in BF16 and use explicit
BF16 query–key products. One rotates the probability and value matrices
before a BF16 multiplication. The other applies packed FP8 PV to the same
kind of inputs. These controls are separate diagnostic forwards. They receive
no credit and do not enter latency measurements. Total variation is half
the sum of absolute differences in next-token probabilities.

The runner also records six provisional timing pairs before checking
proofs. They are labeled `unaudited`. A failed audit disqualifies those
timings as evidence of verified coverage.

## Reproduction

With the patched upstream environment from the project guide, run the CPU
checks from the repository root.

```sh
python -m pytest -q -s packed_attention/test_packed_pv.py packed_attention/test_integrated.py
```

The offline plan neither contacts RunPod nor reads credentials.

```sh
python3 packed_attention/run_pod.py plan --benchmark-arg=--suite=integrated \
  --max-hours=1.5 --max-gpu-price=4.40 --setup-max-minutes=12 --retry-minutes=4 \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1
```

On an authorized H100 with the checkpoint and environment ready, invoke
`python -m packed_attention.benchmark --suite=integrated --model /root/model --out /root/runs/packed`.
Only a final `complete` record is a valid benchmark result.
