# pouw

pouw verifies that a GPU serving an AI model ran the model's matrix
multiplications with the declared weights. It is the verifier for a **proof
of useful work (PoUW)** scheme: while the GPU serves the model, it adds noise
to those multiplications and commits to a hash of every small block of the
results. The verifier recomputes a sample of the blocks and credits the work.

> This branch previews v0.2.0, which is still in review and pinned to
> upstream's open fp8 pull request. The last release is
> [v0.1.0](https://github.com/pacifai/pouw/tree/v0.1.0).

The proof scheme is from
[Proofs of Useful Work from Arbitrary Matrix Multiplication](https://arxiv.org/abs/2504.09971).
The GPU side, a [vLLM](https://github.com/vllm-project/vllm) plugin with its
kernels and proof library, is Pearl Research Labs'
[implementation](https://github.com/pearl-research-labs/pearl), called
*upstream* in this repository. pouw adds the verifier, a CPU prover for the
tests, and patches to the plugin.

## Motivation

Training and inference run on the same chips. A limit on training can be
checked only if the chips declared as serving a model can be shown to spend
their time on it. Proven multiplication with the declared weights, compared
with the GPU's peak rate, bounds the compute left for other work.

pouw is a research prototype. [NEXT_STEPS.md](NEXT_STEPS.md) lists open work.

## How it works

A GPU serving a language model spends most of its time multiplying a batch
of activations `A` by a weight matrix `B`. The verifier issues a **job**
every few seconds, which carries a fresh random value, and a **weights key**
every five minutes. Under each job, the prover runs each multiplication in
three steps:

1. Round `A` and `B` to 8-bit floating point and add noise. The noise for
   `A` derives from the job and from a Merkle root of `A`, so the prover
   fixes its input before it learns the noise, and the work can't be done in
   advance or reused. The noise for `B` derives from the weights key, so the
   prover prepares its noisy weights once for many jobs.
2. Multiply in small blocks of the output, called tiles, and hash each one.
   A tile is 4 rows of `A` times 64 rows of `B`.
3. Remove the noise. Inference continues with the exact product.

A Merkle root is a single hash that commits to every item in a list. When a
job closes, the prover makes a **commitment**: one Merkle root over all the
tile hashes made under the job, with a claim for each multiplication that
gives its shape and the Merkle roots of its `A` and `B`.

A hash of the commitment picks the tiles the prover has to open, each as
likely as its share of the work, so the prover learns the picks only after
it has committed. For each pick, the prover sends the tile's rows of `A`
and Merkle paths that bind them to the commitment. The verifier takes the
tile's rows of `B` from the declared weights, recomputes the tile with
upstream's proof library, and compares its hash with the committed one.

The verifier credits a commitment only if all of these hold:

| Check | Rejects |
|---|---|
| Issued job: the verifier issued the job, and the commitment arrives at most 15 seconds after it | Work done in advance, and old work |
| Declared weights: each claim's shape and Merkle roots of `B` match a declared matrix | Other weights, including a copy with one value changed |
| New work: no multiplication is committed twice under one job | The same work counted twice |
| Every pick opened: each picked tile is opened, and its recomputed hash and Merkle path lead to the committed root | Hashes of tiles the prover didn't compute |

A prover can change a false hash and commit again until the picks miss its
false tiles. The number of picks is sized against that. A commitment that
passes earns the work it claims, less the share that such retries could
hide: `max_hidden_share` in the settings file, 1% by default, which takes
4,414 picks for each commitment
([ADR 0009](docs/decisions/0009-committed-tiles.md),
[ADR 0010](docs/decisions/0010-hidden-share-setting.md)). The tests run each
rejected case against the CPU prover.

### Transcripts

The verifier doesn't have to be online while the prover works. A beacon
issues the jobs and signs each with its issue time. The prover writes its
commitments and openings to a transcript, and gets the beacon's signed
timestamp of each commitment's 32-byte hash. The verifier later checks the
transcript with the beacon's public key: each job's signature, that each
timestamp is within 15 seconds of its job, and then the checks above. The
verifier then trusts whoever holds the beacon's key, and has to credit each
commitment once across the transcripts it reads
([ADR 0011](docs/decisions/0011-transcripts-with-signed-jobs-and-timestamps.md)).

### What runs today

The CPU prover commits tiles and writes transcripts. On a GPU,
[`patches/0008` to `0010`](patches/README.md) make the plugin write every
tile's hash at small batch sizes and in vLLM's default mode. The script that
builds commitments from those hashes and opens the picks ran with the
sessions under "Results" and is not in this repository yet. The code still
holds upstream's lottery proofs (`committed_tiles = false`), which
`scripts/run_e2e.sh` uses and which are being removed.

## Coverage and limits

Proofs cover the four weight multiplications of each transformer layer
(`qkv_proj`, `o_proj`, `gate_up_proj`, and `down_proj`). These run without
noise and earn no credit:

- The output layer (`lm_head`). The plugin adds noise only to the layers
  vLLM builds as linear layers, and vLLM builds the output layer as an
  embedding layer. The proof format takes its shape, so nothing in the
  scheme prevents covering it.
- Attention, which multiplies activations by each other and uses no weights.
- Mixture-of-experts layers. The plugin proves the first of an expert
  layer's two multiplications, and the verifier rejects those proofs.
- Batches below the plugin's minimum (`PEARL_MIN_MINING_TOKENS`, 1,024 rows
  by default and 4 at the least, because a tile takes 4 rows).

Other limits:

- The plugin pads each noisy batch to a fixed number of rows, and the
  padding is committed and credited. At light load the credit overstates
  the work that served requests.
- A proof shows that a multiplication used the declared weights, not that
  its activations came from real requests. The work is still done. Upstream's
  scheme assumes a noisy product costs about the same work whatever its
  inputs ([whitepaper](https://pearlresearch.ai/Pearl_Whitepaper.pdf),
  Assumption 1).
- A proof binds the weight matrix it names. Embeddings, normalization
  weights, and any layer the prover configures the plugin to skip never
  appear in one.
- Any declared matrix earns the same credit per multiply-add, so a prover
  that multiplies by one matrix alone earns full credit.
- Nothing in a commitment shows which GPU did the work.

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

[CONTRIBUTING.md](CONTRIBUTING.md) shows how to run the verifier, the beacon,
and the CPU prover by hand, and how to run on a GPU.

## Supported models

The tests use Llama 3.1 8B from
[`unsloth/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct),
a copy of Meta's checkpoint that downloads with no account. Nothing in the
verifier is tuned to Llama's sizes, but another model needs:

- A bf16 checkpoint. The plugin encodes each weight matrix as 8-bit codes with
  one bf16 scale per eight values, and the verifier encodes the declared
  checkpoint the same way. The declared model is therefore the encoded one.
- Weight matrices named `model.layers.<n>.<name>.weight`. The verifier
  declares those and no others.
- vLLM's fused projections listed in `FUSED` in
  `src/pouw/setup/declared_weights.py`, which holds Llama's two.
- Layers the plugin proves: vLLM linear layers with an inner dimension `k`
  that is a multiple of 512 between 1,024 and 42,496, and a number of
  outputs that is a multiple of 64.

With tensor parallelism, vLLM splits each matrix across several GPUs. Set
`tensor_parallel` in the settings file to the number of GPUs, and the
verifier declares each shard in place of the whole matrix
([ADR 0008](docs/decisions/0008-tensor-parallel-shards.md)).

## Results

Measured on rented NVIDIA H100s on 2026-12-21 and 2026-12-22, serving
`unsloth/Meta-Llama-3.1-8B-Instruct` with the plugin patched by `0008` to
`0010`. The plugin ran with a minimum batch of 4 rows and batch sizes from
64 rows up; at its defaults, batches under 1,024 rows run without noise. The
commitments used the default `max_hidden_share`, and a longer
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
multiplication, which a small batch spreads over less work.

![Coverage by load](docs/figures/coverage.png)

Coverage is the share of a model's multiply-adds that ran the noisy
multiplication. It was 92% to 96% under every load. The rest is the output
layer, up to 6% during generation, and attention, under 4%, whose share
grows with the length of the context. Coverage was measured in vLLM's eager
mode.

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

Earlier measurements, made with upstream's lottery proofs and its 7-bit
proofs, are in the [decision records](docs/decisions/) and in this file at
[v0.1.0](https://github.com/pacifai/pouw/tree/v0.1.0).

## Security

The verifier and the beacon trust every client that connects to their
sockets. Run them only where access to the socket is controlled. With
`--tcp`, they listen on 127.0.0.1 unless you pass `--allow-remote`. To
report a vulnerability, see [SECURITY.md](SECURITY.md).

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
