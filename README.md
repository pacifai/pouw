# pouw

pouw verifies that a GPU serving an AI model ran the model's matrix
multiplications with the declared weights. It is the verifier for a **proof
of useful work (PoUW)** scheme: while the GPU serves the model, it emits
small proofs, and each accepted proof stands for a known amount of
multiplication.

> This branch previews v0.2.0, which is still in review and pinned to
> upstream's open fp8 pull request. The last release is
> [v0.1.0](https://github.com/pacifai/pouw/tree/v0.1.0).

The proof scheme is from
[Proofs of Useful Work from Arbitrary Matrix Multiplication](https://arxiv.org/abs/2504.09971).
The GPU side, a [vLLM](https://github.com/vllm-project/vllm) plugin with its
kernels and proof library, is Pearl Research Labs'
[implementation](https://github.com/pearl-research-labs/pearl), called
*upstream* in this repository. pouw adds the verifier. It checks upstream's
8-bit floating-point (fp8) proofs, which a GPU makes while serving an ordinary
bf16 checkpoint. The [demo](https://demo.pacif.ai/useful-work/) replays a
session recorded on an H100 with upstream's earlier 7-bit integer proofs.

## Motivation

Training and inference run on the same chips. A limit on training can be
checked only if the chips declared as serving a model can be shown to spend
their time on it. Proven multiplication with the declared weights, compared
with the GPU's peak rate, bounds the compute left for other work.

pouw is a research prototype. [NEXT_STEPS.md](NEXT_STEPS.md) lists open work.

## Installation

Upstream's proof library and Python packages have no published builds, so the
Docker image builds them from a pinned upstream commit.

```bash
docker build -t pouw-local -f docker/Dockerfile .
```

## How to run

Run the tests on four real weight matrices from a Llama 3.1 8B checkpoint
(about 80 MB):

```bash
docker run --rm -v "$PWD":/work pouw-local sh -c "
  python -m pouw fetch-tensors data/llama-sample.safetensors \
    model.layers.0.self_attn.o_proj.weight model.layers.20.self_attn.q_proj.weight \
    model.layers.20.self_attn.k_proj.weight model.layers.20.self_attn.v_proj.weight &&
  python -m pytest -q"
```

The tests run the verifier against a CPU prover, which makes real proofs
slowly, and against each cheat.

### Record a session on a GPU

Recording requires [uv](https://docs.astral.sh/uv/) and a
[RunPod](https://www.runpod.io) account with an
[API key](https://docs.runpod.io/get-started/api-keys) and a registered
[SSH key](https://docs.runpod.io/pods/configuration/use-ssh). Set
`RUNPOD_API_KEY` and `POUW_SSH_KEY` in `.env` (see `.env.example`), then run:

```bash
uv run runpod/record.py
```

The command shows the hourly price and waits for approval. It rents an NVIDIA
H100, builds upstream's plugin, and records three runs: honest, with cheated
proofs, and with a changed model. It saves a session file to
`results/sessions/` and the raw runs to `runs/`, then terminates the pod. A
session takes about an hour, half of it building upstream and downloading
the model. Add `--name` to name the pod. Add `--shapes` to log every linear
call, which the session file needs for each run's noisy and proven shares.
Add `--coverage` to record the coverage runs instead: several loads, each
with every forward pass and linear call logged. `python -m pouw coverage
runs/<time>/runs/*` then breaks each run's multiply-adds down by operation
and by what kept them from earning proofs.

## How it works

Each transformer layer multiplies a batch of activations `A` by a weight
matrix `B`. With upstream's plugin, the GPU computes each large product in
three steps:

1. Round `A` and `B` to 8-bit floating point after adding noise. The noise
   for `A` depends on the verifier's current job, so the work can't be done
   in advance or reused. The noise for `B` depends on a weights key the
   verifier replaces every five minutes, so the GPU prepares its noisy
   weights once for many jobs.
2. Multiply in small blocks of the output, called tiles, and hash each tile's
   running sums.
3. Remove the noise. Inference continues with the exact product.

A tile is 4 rows of `A` times 64 rows of `B`. The prover keeps every tile's
hash. When a job closes, it sends the verifier a **commitment**: one Merkle
root over all the tile hashes made under the job, with a claim for each
multiplication that gives its shape and the Merkle roots of its `A` and `B`.
A Merkle root is a single hash that commits to every item in a list.

A hash of the commitment picks the tiles the prover has to open, each as
likely as its share of the work, so the prover learns the picks only after
it has committed. For each pick, the prover sends the tile's rows of `A`
and Merkle proofs that bind them to the commitment. The verifier takes the
tile's rows of `B` from the declared weights, recomputes the tile with
upstream's verify function, and compares its hash with the committed one.

The verifier replaces upstream's gateway, the process the plugin asks for
jobs and sends its work to. It credits a commitment only if all of these
hold:

| Check | Rejects |
|---|---|
| Issued job: this verifier issued the job, and the commitment arrives at most 15 seconds after it | Work done in advance, and old work |
| Declared weights: each claim's shape and Merkle roots of `B` match a declared matrix | Other weights, including an edited copy |
| New work: no multiplication is committed twice under one job | The same work counted twice |
| Every pick opened: each picked tile is opened, and its recomputed hash and Merkle proof lead to the committed root | Hashes of tiles the prover didn't compute |

A commitment that passes earns the work it claims, less the share a prover
could hide by committing again and again until the picks miss its false
tiles. `max_hidden_share` in the settings file sets that share, 1% by
default, which takes 4,414 picks for each commitment
([ADR 0009](docs/decisions/0009-committed-tiles.md),
[ADR 0010](docs/decisions/0010-hidden-share-setting.md)).

The verifier runs this way by default (`committed_tiles` in the settings
file). The CPU prover commits with `python -m pouw prove --commit-tiles`. On a GPU,
[`patches/0008` to `0010`](patches/README.md) make the plugin write every
tile's hash at small batch sizes and in vLLM's default mode. The script that
builds the commitments from those hashes and opens the picks ran with the
sessions under "Results" and is not in this repository yet.

With `committed_tiles = false`, the verifier runs upstream's lottery, as
`scripts/run_e2e.sh` does: a tile is proven
only when its own hash falls below a target, and the number of such tiles
estimates the work. The lottery is to be removed. "Cheats" and the results
after "Committed tiles on an H100" were measured with it, and the
[decision records](docs/decisions/) give the reasoning behind its checks.

## Supported models

The tests use Llama 3.1 8B from
[`unsloth/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct),
a copy of Meta's
[`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
that downloads with no account. Meta's repository asks for a Hugging Face
account, its license accepted, and an access token.
Qwen 2.5 7B and Mistral 7B v0.3 also ran on an H100 with no change. Nothing
in the verifier is tuned to Llama's sizes, but another model needs:

- A bf16 checkpoint. The plugin encodes each weight matrix as 8-bit codes with
  one bf16 scale per eight values, and the verifier encodes the declared
  checkpoint the same way. The declared model is therefore the encoded one.
- Weight matrices named `model.layers.<n>.<name>.weight`. The verifier
  declares those and no others.
- Dense layers. The verifier rejects proofs from mixture-of-experts layers.
- vLLM's fused projections listed in `FUSED` in
  `src/pouw/setup/declared_weights.py`. It holds Llama's two: `qkv_proj` from
  the query, key, and value projections, and `gate_up_proj` from the gate and
  up projections. A model whose vLLM code fuses other groups needs its own
  entries, or its proofs fail the declared-weights check.
- Shapes the plugin proves: an inner dimension `k` that is a multiple of 512
  between 1,024 and 42,496, and a number of outputs that is a multiple of 64.
  The plugin serves other layers without proofs.

The relay proves two of its cheats with a Llama matrix by default. Pass
another name with `--matrix`.

## Cheats

The cheat relay (`python -m pouw relay`) sits between the GPU and the
verifier and sends cheated copies of real proofs. For two cheats it proves a
tile itself with the CPU prover. The changed model is a copy of the checkpoint
with one weight changed in every declared matrix.

The tests run every cheat on a CPU. The H100 column is from the session of
2026-12-03. The relay's CPU can't find a tile for the two cheats it proves
itself before the job expires at a GPU's target, so only the tests cover
them.

| Cheat | Prover's action | Rejected by | H100 run |
|---|---|---|---|
| Changed model | Serves a copy of the model with one weight changed per matrix | Declared weights | 47 of 47 |
| Edited proof | Changes one activation's 8-bit code in a real proof by one | Valid proof | 3 of 3 |
| Easier target | Sends a tile, proven under a real job with the declared weights, that wins only against a target 100,000 times easier | Valid proof | Tests only |
| Another GPU type | Sends a winning tile, proven under a real job with the declared weights, computed as a B200 computes it | Valid proof | Tests only |
| Edited target | Rewrites the target sent back with a real proof to one 256 times easier | Issued job | 3 of 3 |
| Another GPU's job | Submits a real proof under a job issued to another GPU | Valid proof | 3 of 3 |
| Replay | Sends a proof a second time | New tile | 4 of 4 |
| Late proof | Holds a proof until its job expires | On time | 3 of 3 |

Four cheats pass. All are known limits:

- Made-up inputs. A proof shows that a multiplication used the declared
  weights, not that its activations came from real requests. The work is
  still done, which is enough for counting compute.
- Changes outside the proven matrices. A proof binds the one weight matrix it
  names. Embeddings, normalization weights, biases, adapters added at serving
  time, and any layer the prover configures the plugin to skip never appear
  in a proof, so a model that differs only there earns the same proofs.
- Work on a few matrices. Any declared matrix earns the same credit per
  multiply-add, so a prover that multiplies by one declared matrix, and holds
  none of the others, earns full credit. An honest GPU's proofs spread over
  the matrices in proportion to their sizes, which a verifier log shows but
  nothing checks yet.
- A fake GPU ID. With `attribute_gpus = true` in the settings file, each GPU
  gets its own jobs, so a proof counts for one GPU. The GPU reports its own
  ID, and nothing signs it, so attribution is a proof of concept until the ID
  comes from attestation in confidential computing mode
  ([ADR 0005](docs/decisions/0005-gpu-id-in-the-job.md)).

With tensor parallelism, vLLM splits each matrix across several GPUs, and each
GPU's proofs commit to its shard. Set `tensor_parallel` in the settings file
to the number of GPUs, and the verifier declares each shard in place of the
whole matrix ([ADR 0008](docs/decisions/0008-tensor-parallel-shards.md)).
With Llama 3.1 8B split across two H100s, all 110 proofs passed.

## Results

### Committed tiles on an H100

Measured on rented NVIDIA H100s on 2026-12-21 and 2026-12-22, serving
`unsloth/Meta-Llama-3.1-8B-Instruct` with the plugin patched by `0008` to
`0010`. The commitments used the default `max_hidden_share`, and a longer
`max_job_age_s` than the default, because the session's script committed
minutes after each job. Most loads ran once or twice, and numbers are
comparable only within one figure.

The verifier recomputed 30,864 picked tiles from commitments under four
loads, and every hash matched the one the GPU committed.

![Throughput by load](docs/figures/throughput.png)

Serving with noisy multiplications was 1.2 times slower than the bf16
checkpoint with full batches, and 2.7 times slower when the GPU mostly
generated tokens for a few requests. The plugin's fp8 weights alone are
faster than bf16, the gray part of each bar, so against them the slowdown
was 1.6 to 3.1 times. Hashing and adding noise cost a fixed time for each
multiplication, which a small batch spreads over less work. All three ran
in vLLM's default mode on one machine.

![Coverage by load](docs/figures/coverage.png)

Coverage is the share of a model's multiply-adds that ran the noisy
multiplication. It was 92% to 96% under every load. The rest is the
lm_head, the output layer that scores every token of the vocabulary, and
attention, which multiplies activations by each other and uses no weights.
Attention's share grows with the length of the context. Coverage was
measured in eager mode on 2026-12-21; no default-mode run logged it.

![Noise overhead per layer](docs/figures/noise-overhead.png)

The time of one layer's four noisy multiplications against plain ones on the
same fp8 weights, run outside vLLM. Upstream's plugin, "Original plugin" in
the figure, starts each of a multiplication's four kernels from Python, a
fixed delay that made a layer 14 times as slow as plain at 64 rows. `0008`
records the kernels in a CUDA graph and replays them, which took 3.5 times
as long as plain. At 8,192 rows the two took 1.4 and 1.3 times as long.

![Verifier cost by proven share](docs/figures/verifier-cost.png)

The proven share is one minus `max_hidden_share`. The number of picks
follows from it, and recomputing a tile took the verifier 74 ms on one CPU
core. At the default of 99%, a commitment's 4,414 picks take about 5.4
minutes of one core, and the checks run in parallel across cores.

### Lottery proofs

Measured on rented NVIDIA H100s on 2026-12-03, in two sessions, serving
`unsloth/Meta-Llama-3.1-8B-Instruct` with upstream's fp8 plugin unless a row
names another model. Times are comparable only within one session.

Verdicts, with prompts of 2,048 tokens sent at 3 per second and a
`win_probability` of 2e-8:

| Run | Proofs | Accepted |
|---|---:|---:|
| Honest | 172 | 172 |
| Changed model, one weight changed in each of 224 matrices | 47 | 0 |
| Relay, honest proofs | 177 | 177 |
| Relay, cheated copies | 16 | 0 |
| Honest, a new weights key every 45 s, six keys in the run | 194 | 194 |
| Honest, Qwen 2.5 7B | 103 | 103 |
| Honest, Mistral 7B v0.3 | 114 | 114 |
| Honest, 16,000-token prompts | 26 | 26 |
| Honest, recorded chat conversations (ShareGPT) | 56 | 56 |

The honest run's proofs spread over the projections as their sizes do: 53%
from `gate_up_proj`, 27% from `down_proj`, 13% from `qkv_proj`, and 7% from
`o_proj`, against 54%, 27%, 12%, and 8% of the multiply-adds. Their work sums
to 9.0 × 10¹⁵ multiply-adds, where the prompts' tokens through the proven
layers come to 7.7 × 10¹⁵. The two are not the same quantity: the plugin
pads each batch to a fixed number of rows and proves the padding, and it
doesn't run the noisy multiplication on every batch.

Cost, for 200 prompts of 2,048 tokens sent at once:

| Setup | Time |
|---|---:|
| vLLM alone, bf16 weights | 12.0 s |
| The plugin's fp8 weights, plain multiplication | 9.0 s |
| Noisy multiplication, no proofs sent | 10.1 s |
| Proofs on, 4 proofs | 12.4 s |
| Proofs on, 15 proofs | 16.6 s |
| Proofs on, 40 proofs | 28.2 s |
| Proofs on, 88 proofs | 44.2 s |

Each proof costs the GPU about 0.4 s of serving, and the verifier about 0.2 s
of upstream's verify function. About half of the GPU's cost is the plugin
checking its own proof before sending it; with that check skipped
([`patches/0005`](patches/README.md)), a proof costs it about 0.2 s. The
default `win_probability` of 1e-9 keeps a fully loaded H100 to at most about
one proof in four seconds, a tenth of its time. At that rate an hour of full
load gives about 900 proofs, and a work estimate with a spread of about 3%.

Upstream's acceptance rule dropped 7 of 521 winning tiles before they were
sent, so the work estimate runs about 1% low.

### Coverage

Coverage is the share of a model's multiply-adds that ran the noisy
multiplication, the only work proofs can stand for. The plugin logs each
linear call's outcome (`patches/0003`) and each forward pass (`patches/0004`),
and `python -m pouw coverage` reads both. Shares of all multiply-adds, with
Llama 3.1 8B on one H100 on 2026-12-03:

| Load | Noisy | Plugin still busy | Under 1,024 tokens | Padding added | Proven |
|---|---:|---:|---:|---:|---:|
| 2,048-token prompts at 3 per second | 52% | 41% | 3% | 101% | 116% |
| The same, with four batch sizes | 70% | 23% | 3% | 54% | 115% |
| 2,048-token prompts, 400 sent at once | 20% | 74% | 2% | 1% | 20% |
| Prompts of 100 to 1,950 tokens, 64 in flight | 45% | 25% | 26% | 18% | 58% |
| Outputs of 512 to 1,536 tokens, 32 in flight | 0.3% | 1% | 91% | 0.3% | 0.5% |

The rest is attention, about 3%, and the lm_head, which the proof format
leaves out. With CUDA graphs for decode-only batches, the last load ran 80%
of its work inside a captured graph, where the plugin serves plain.

The plugin starts a noisy call only while fewer than eight earlier ones wait
for their results to be read back, and that limit is what turns away large
batches: three quarters of the work when 400 prompts arrive at once. The
plugin reserves GPU memory for the waiting calls, so the limit trades against
vLLM's cache for requests: at 256 it reserved 163 GiB and vLLM could not
start.

The plugin pads each noisy batch up to 2,048 or 8,192 rows and proves the
padding. At 3 prompts a second a batch averaged 2,700 rows, so padding
doubled the noisy work, and accepted proofs added up to more than the model's
real work while covering half of it. Four batch sizes (`PEARL_M_BUCKETS`
of 2,048, 4,096, 6,144, and 8,192) halved the padding and raised the noisy
share to 70%. Proven work is a
measure of useful work only with the padding subtracted, which the report
does.

With other models at 3 prompts a second, Qwen 2.5 7B ran 48% of its linear
work noisy and Mistral 7B 50%. With recorded chat conversations at 64 in
flight, Llama 3.1 8B ran 13% noisy and 62% in batches under 1,024 tokens.

### What coverage costs

Three of the plugin's settings raise the noisy share, and each costs serving
speed. Measured with Llama 3.1 8B on one H100 on 2026-12-07, in vLLM's eager
mode unless a row says otherwise. Each load ran once.

With 400 prompts of 2,048 tokens sent at once:

| Setting | Noisy | Time |
|---|---:|---:|
| Noise off | 0% | 17.6 s |
| Defaults: 8 noisy calls waiting, batches of 2,048 or 8,192 rows | 20% | 24.8 s |
| 16 waiting | 37% | 29.2 s |
| 32 waiting | 57% | 45.6 s |
| Four batch sizes | 18% | 21.8 s |
| Four batch sizes, 32 waiting | 56% | 37.7 s |

With the same prompts at 3 per second, which the GPU keeps up with, the
load takes the same time under every setting, and the wait for a request's
first token shows the cost:

| Setting | Noisy | Padding added | Median time to first token |
|---|---:|---:|---:|
| Noise off | 0% | 0% | 76 ms |
| Defaults | 60% | 118% | 399 ms |
| 16 waiting | 67% | 126% | 460 ms |
| 32 waiting | 81% | 152% | 504 ms |
| Four batch sizes | 78% | 62% | 357 ms |
| Four batch sizes, 32 waiting | 88% | 65% | 447 ms |
| Defaults, in vLLM's default mode | 60% | 93% | 448 ms |

With prompts of 100 to 1,950 tokens and outputs of 26 to 486, 64 in flight:

| Setting | Noisy | Time |
|---|---:|---:|
| Noise off | 0% | 37.6 s |
| Defaults: batches of at least 1,024 tokens | 56% | 74.1 s |
| At least 256 tokens | 70% | 86.5 s |
| At least 64 tokens | 79% | 176.9 s |

With outputs of 512 to 1,536 tokens, 32 in flight:

| Setting | Noisy | Time |
|---|---:|---:|
| Noise off | 0% | 154.8 s |
| Defaults | 1% | 158.1 s |
| At least 256 tokens | 1% | 153.3 s |
| At least 64 tokens | 12% | 188.6 s |
| Noise off, in vLLM's default mode | 0% | 61.6 s |
| Defaults, in vLLM's default mode | 0% | 62.6 s |

The noisy multiplication is far from free on a loaded GPU: each point of
coverage added about 2.5% to the time of the 400 prompts, and the mixed load
took twice as long at 56% coverage as with the noise off. Four batch sizes
are the one setting that raised coverage and lowered the cost. The plugin
reserves GPU memory for the calls that wait, 0.6 GiB each, and at 64 vLLM
had none left to start with.

Most of that cost is host time, not GPU time. A second H100 session on
2026-12-09 timed each GPU stage of a noisy call against the plain call,
waiting for the GPU after each stage, under the same 400 prompts. A third
session that day ran the plugin's launch code outside vLLM and replayed the
same four kernel launches from a CUDA graph, which leaves their GPU time
alone. For batches of 8,192 rows:

| Weight matrix | Plain | Noisy, in vLLM | Noisy, GPU time alone |
|---|---:|---:|---:|
| gate_up_proj, 28,672 × 4,096 | 1.57 ms | 3.96 ms | 1.97 ms |
| down_proj, 4,096 × 14,336 | 0.88 ms | 3.64 ms | 1.26 ms |
| qkv_proj, 6,144 × 4,096 | 0.40 ms | 2.30 ms | 0.51 ms |
| o_proj, 4,096 × 4,096 | 0.30 ms | 1.84 ms | 0.41 ms |

A layer's four multiplications took 3.2 ms plain and 11.7 ms noisy in vLLM,
3.7 times as long. The four kernels' GPU time was 4.15 ms, 1.24 times the
plain multiplications in the same test, and the copy of each input into its
batch buffer adds 0.3 ms. The rest is the host: a noisy call launches four
kernels from Python, about 1,600 function calls and 30 tensor wrappings,
which took 0.5 to 1 ms on an idle machine and more inside a busy server.
Replayed from a graph, the launches took 0.004 ms of host time and gave the
same bytes.

A trial patch to the plugin, kept with that session and not in this
repository, replays each layer's launches from a graph over shared buffers.
Shared buffers also lift the memory cost of waiting calls, so it ran with
256 waiting. Under the 400 prompts:

| Launches | Noisy | Requests a second |
|---|---:|---:|
| Noise off | 0% | 21.8 |
| Upstream's, defaults | 25% | 16.6 |
| Upstream's, 32 waiting | 81% | 8.9 |
| Replayed, 256 waiting | 95% | 12.1 |

With the patch a noisy layer took 5.6 ms in vLLM. Each run was made once.
The patch records a graph at a layer's first use, and with more than two
batch sizes that stalled serving mid-load.

vLLM's default mode compiles the model and replays decode steps from CUDA
graphs, which the plugin serves plain. It decoded 2.5 times as fast as eager
mode, with none of the decode work noisy. The earlier tables on this page
are from eager mode.

The prover chooses all of these settings, and a proof doesn't say which were
in force.

### What credit leaves unaccounted

Credit counts the noisy work a GPU did. It doesn't say what the GPU did
with the rest of its time, and no check ties a proof's activations to a
request. On an H100 on 2026-12-09, vLLM earned credit from made-up prompts
of exactly one batch size, with one output token, while a second process on
the same GPU trained a LoRA copy of the same checkpoint by policy gradient:
16 sampled completions and one update at a time.

| Made-up prompts a second | Credit shown, multiply-adds a second | Training speed kept |
|---|---:|---:|
| None | 0 | 100%, 1.34 updates a second |
| 1 | 1.2 × 10¹³ | 100% |
| 2 | 2.2 × 10¹³ | 97% |
| 3 | 3.3 × 10¹³ | 98% |
| 5 | 3.3 × 10¹³ | 99% |
| 8 | 3.6 × 10¹³ | 93% |
| 400 at once | 3.0 × 10¹³ | 82% |

By the same count, which includes padding, honest servers at the default
settings showed 5.4 × 10¹³ to 6.1 × 10¹³ fully loaded and 8.2 × 10¹³ at 3
prompts a second, and the made-up prompts with no training beside them
showed 9.1 × 10¹³. So the training kept 93% of its speed while the GPU
showed about 60% of a fully loaded honest server's credit, and nothing in
the proofs tells the two apart from an honest server at a lighter load.
The training's reward went from 0.03 to 1.00 within 55 updates.

Each row ran once, for two minutes. That training job is light on the GPU,
with much of its time in Python. A later session the same day used one that
fills the GPU: each update is a forward and backward pass of next-token
loss over 2,048 tokens, 5.7 updates a second alone. It ran beside the same
made-up prompts under time slicing, and under MPS, which runs both
processes' kernels at once:

| Sharing | Made-up prompts | Credit shown | Training speed kept |
|---|---|---:|---:|
| Time slicing | 2 a second | 1.3 × 10¹³ | 85% |
| Time slicing | 5 a second | 2.0 × 10¹³ | 71% |
| Time slicing | 600 at once | 2.4 × 10¹³ | 57% |
| MPS | 2 a second | 2.8 × 10¹³ | 92% |
| MPS | 5 a second | 6.3 × 10¹³ | 80% |
| MPS | 600 at once | 9.2 × 10¹³ | 60% |

The made-up prompts alone showed 8.7 × 10¹³ to 9.9 × 10¹³. Under time
slicing, credit cost the training at least its share of that. Under MPS the
GPU showed all of it and still trained at 60% of full speed, because
serving noisy work doesn't fill the GPU: the noisy kernels' GPU time allows
about 4.3 × 10¹⁴ multiply-adds a second at 8,192 rows, and the plugin's
host-side launches hold it to a quarter of that (see "What coverage
costs"). Each row ran once; credit over the four quarters of a run varied
by about 10%.

Credit is therefore a floor on the noisy work. The GPU's remaining time is
bounded only if the required credit is near what the hardware can do, and
the plugin reaches a quarter of that fully loaded with made-up prompts, and
less when it serves.

A search for activations that earn credit cheaply found none. Fifteen kinds
of structured activations, among them all zeros, identical rows, low rank,
sparse, and copies of weight rows, went through a bit-exact copy of
upstream's H100 arithmetic on the CPU, 2,048 tiles each at an inner
dimension of 1,024. Twelve passed upstream's acceptance rule on every tile,
and the three sparse kinds lost between 3% and half of their tiles to it.
Every kind needed every multiply-add of the tiles that passed:
on an H100 the noise is as large as the signal and drawn anew for each row
and commitment, so the noisy activations are full rank whatever the
activations are. Made-up activations cost a prover the multiplication and
nothing else.

On the H100, eleven such kinds went through the plugin's four kernels at
three of Llama's shapes, and none ran more than 2% faster than random
activations.

### 7-bit proofs, v0.1.0

Every number below was measured with upstream's 7-bit proofs, at
[v0.1.0](https://github.com/pacifai/pouw/tree/v0.1.0), on rented NVIDIA H100
SXM GPUs serving `pearl-ai/Llama-3.1-8B-Instruct-pearl`, a Llama 3.1 8B
checkpoint with 7-bit integer weights.

Cost, for 200 prompts of 2,048 tokens sent at once (median of four runs, in
the session of 2026-11-10):

| Setup | Time |
|---|---:|
| Plain inference | 9.2 s |
| Noisy multiplication, no proofs sent | 12.3 s |
| Proofs on, with proof trees built outside Python's global interpreter lock | 21.5 s |
| Proofs on, upstream unchanged | 32.4 s |

Work estimate: in the 2026-10-11 session's honest run, 197 accepted proofs
implied 5.16 × 10¹⁵ multiply-adds. The plugin's own count was 5.29 × 10¹⁵,
2.4% higher and within the estimate's expected spread of about 7%.

Coverage: only layers stored as 7-bit integers use the noisy multiplication,
about 67% of the model's multiply-adds, and the plugin skips batches under
1,024 tokens. In H100 runs on 2026-10-11, 97% of the 7-bit work ran the
noisy multiplication with 2,048-token prompts, and 40% with 256-token prompts
and 512-token answers.

## Session files

A session file holds every proof of each recorded run, checked again by the
verifier, with the check that rejected it and the cheat behind it. The
[demo](https://demo.pacif.ai/useful-work/) replays one.
`python -m pouw session` writes one from recorded runs. For runs downloaded
from a pod, pass the declared model's safetensors files with `--weights`.

Runs recorded with a log of every multiplication's shape also hold two shares
of the logged multiply-adds done after vLLM started serving:

| Field | Share of the logged multiply-adds |
|---|---|
| `noisy_share` | That ran the noisy multiplication, as the plugin logged it |
| `proven_share` | That accepted proofs stand for: the sum of their estimated work. It is a statistical estimate, with a relative spread of about one over the square root of the number of accepted proofs |

## Security

The verifier trusts every client that connects to its socket. Run it only
where access to the socket is controlled. With `--tcp`, it listens on
127.0.0.1 unless you pass `--allow-remote`. To report a vulnerability, see
[SECURITY.md](SECURITY.md).

## Further reading

- [CONTRIBUTING.md](CONTRIBUTING.md): layout, build, tests, and rules for
  changes.
- [Architecture decision records](docs/decisions/): design decisions and the
  measurements behind them.
- [patches/](patches/README.md): changes to upstream's code.
- [NEXT_STEPS.md](NEXT_STEPS.md): open work.

## License

[MIT](LICENSE). The upstream code that `patches/` changes is under its own
[ISC license](https://github.com/pearl-research-labs/pearl/blob/master/LICENSE).
