# pouw

pouw verifies that a GPU serving an AI model ran the model's matrix
multiplications with the declared weights. It is the verifier for a **proof
of useful work (PoUW)** protocol: while the GPU serves the model, it adds
noise to those multiplications and commits to a hash of every small block of
the results. The verifier recomputes a sample of the blocks and credits the
work.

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
of activations `A` by a weight matrix `B`. A **beacon** issues a fresh random
**activations key** every five seconds, and a **weights key** every five
minutes. Under each activations key:

1. **Noisy multiply.** The prover quantizes `A` and `B` to 8 bits, adds noise,
   and multiplies in small blocks of the output, called tiles: 4 rows of `A`
   by 64 rows of `B`. It hashes each tile, then removes the noise. The noise
   for `A` depends on the key and on `A` itself, so the work can't be done in
   advance or reused.
2. **Commit.** The prover sends one Merkle root over every tile's hash, and a
   claim for each multiplication: its shape, and the Merkle roots of `A` and
   `B`. A Merkle root is a single hash that fixes every item of a list.
3. **Open.** A hash of the commitment picks tiles, each as likely as its share
   of the work, so the prover learns the picks only once it has committed. It
   sends each picked tile's rows of `A`, with Merkle paths that lead to its
   commitment.
4. **Check.** The verifier takes the rows of `B` from the declared weights,
   recomputes each picked tile, and compares the hashes.

| The verifier requires | So these earn nothing |
|---|---|
| The activations key came from the beacon, at most 15 seconds before the commitment arrived | Work done in advance, and a late commitment |
| Every claim's `B` is a declared weight matrix | Other weights, including one changed value |
| No multiplication was already committed under the key | The same work committed twice |
| Every picked tile recomputes to the hash that was committed | Made-up hashes, and a picked tile left unopened |
| The tile wasn't easy to compute, and isn't padding | Crafted easy inputs, and batches filled with zeros |

A commitment that passes is credited the **proven share** of its work, 99% by
default, which takes 4,414 picks. A prover can commit again until the picks
miss a false tile, and the number of picks is sized against that
([record 0010](docs/decisions/0010-proven-share.md)). The filtered tiles of
the last row lower the credit and void nothing
([record 0012](docs/decisions/0012-filtered-tiles-lower-the-credit.md)).

The verifier doesn't have to be online while the prover works. The prover can
write its commitments and openings to a **transcript**, with the beacon's
signature on the keys and on the time it saw each commitment, and the verifier
checks it later ([record 0011](docs/decisions/0011-transcripts.md)).

### What runs today

- **On a CPU:** the whole protocol, with a slow honest prover. The
  [tests](docs/testing.md) run every row of the table above against it.
- **On a GPU:** patches to the plugin write every tile's hash, at small batch
  sizes too, and a committer beside the server commits to them and opens the
  picks. The patched plugin passed [a short test](scripts/gpu_test.py) on H100s
  on 2026-12-30, at the upstream version that the code uses now. The committer
  hasn't passed a test beside a GPU server yet. The results below come from an
  earlier version of both.

## Coverage and limits

The noise covers every multiplication by a weight matrix in a dense model: the
four of each transformer layer (`qkv_proj`, `o_proj`, `gate_up_proj`, and
`down_proj`), and the output layer (`lm_head`), which turns the last layer's
output into a score for each token. Upstream's plugin leaves the output layer
out, and a patch adds it
([record 0013](docs/decisions/0013-cover-the-output-layer.md)). That patch was
part of the H100 test. These run without noise and earn no credit:

- Attention, which multiplies activations by each other and uses no weights.
- An output layer that shares its weights with the embeddings, or whose
  vocabulary isn't a multiple of 64.
- Mixture-of-experts layers. Upstream's plugin adds noise to part of them on
  newer GPUs, and pouw doesn't verify it.
- Batches outside the plugin's limits, 2,048 to 4,096 rows by default. A patch
  sets them, down to a single row: a tile takes 4, and rows of zeros fill it.
- Forward passes that vLLM runs outside its CUDA graphs. It records graphs for
  up to 512 rows on an H100 unless told otherwise, so with every default a
  dense model runs without noise. `scripts/serve.sh` sets both limits. The
  output layer has graphs of its own.

Other limits:

- Credit shows that the work was done with the declared weights, not that its
  activations came from real requests. Upstream's scheme assumes that a noisy
  product costs about the same work whatever its inputs
  ([whitepaper](https://pearlresearch.ai/Pearl_Whitepaper.pdf), Assumption 1).
- Embeddings, normalization weights, and any layer that the prover tells the
  plugin to skip never appear in a claim. Any declared matrix earns the same
  credit, so a prover that multiplies by one matrix alone earns full credit.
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

To see a commitment checked, run a live verifier and the CPU prover in the
same image. A small proven share keeps it short:

```bash
echo "proven_share = 0.5" > local.toml
python -m pouw verify --weights data/llama-sample.safetensors --settings local.toml --log log.jsonl &
# Once it prints "listening":
python -m pouw prove --weights data/llama-sample.safetensors --settings local.toml \
  --matrix model.layers.0.self_attn.o_proj.weight --m 4 --commitments 1
python -m pouw credit log.jsonl
```

[CONTRIBUTING.md](CONTRIBUTING.md) lists the commands, and shows how to write
and check a transcript and how to run on a GPU.

## Supported models

The tests use Llama 3.1 8B from
[`unsloth/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct),
a copy of Meta's checkpoint that downloads with no account. Nothing in the
verifier is tuned to Llama's sizes, but another model needs:

- A bf16 checkpoint. The plugin quantizes each weight matrix to 8-bit codes
  with one bf16 scale for eight values, and the verifier quantizes the
  declared checkpoint the same way.
- Weight matrices named `model.layers.<n>.<name>.weight`, and an output layer
  named `lm_head.weight`. The verifier declares those and no others.
- vLLM's fused projections listed in `FUSED` in
  `src/pouw/setup/declared_weights.py`, which holds Llama's two.
- Layers the plugin adds noise to: vLLM linear layers with an inner dimension `k`
  that is a multiple of 512 between 1,024 and 42,496, and a number of
  outputs that is a multiple of 64.

With tensor parallelism, vLLM splits each matrix across several GPUs. Set
`tensor_parallel` in the settings file to the number of GPUs, and the
verifier declares each shard in place of the whole matrix
([record 0008](docs/decisions/0008-tensor-parallel-shards.md)).

## Results

Measured on rented NVIDIA H100s on 2026-12-21 and 2026-12-22, serving
`unsloth/Meta-Llama-3.1-8B-Instruct`. **Every figure is of upstream's plugin of
2026-11-30**, commit
[`9785d90b`](https://github.com/pearl-research-labs/pearl/commit/9785d90bd4d98a52b804d4438328bff6d6ebfc1d),
with the patches that pouw had for it
([commit `db952d7`](https://github.com/pacifai/pouw/tree/db952d7/patches)). Upstream rebuilt the
plugin in December, so the figures say nothing about its speed today.

The plugin ran with a minimum batch of 4 rows and batch sizes from 64 rows
up; at its defaults then, batches under 1,024 rows ran without noise. The
commitments used the default proven share, and a longer maximum key age than
the default, because the session's script committed minutes after each key was
issued. Most loads ran once or twice, and numbers are comparable only within
one figure. The code has changed since, and
[docs/testing.md](docs/testing.md) lists what the next session has to repeat.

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
grows with the length of the context. The output layer ran without noise in
this session, before the patch that adds it. Coverage was measured in vLLM's
eager mode.

![Noise overhead per layer](docs/figures/noise-overhead.png)

The time of one layer's four noisy multiplications against plain ones on the
same fp8 weights, run outside vLLM. "Original plugin" is upstream's of
2026-11-30, which started each of a multiplication's four kernels from
Python, a fixed delay that made a layer 14 times as slow as plain at 64 rows.
It added no noise below 1,024 rows by itself, so that point is one that
pouw's settings asked for. Recording the kernels in a CUDA graph and replaying
them took 3.5 times as long as plain. At 8,192 rows the two took 1.4 and 1.3
times as long. Upstream's plugin now records them in vLLM's graphs itself, and
the chart doesn't show its overhead.

![Verifier cost by proven share](docs/figures/verifier-cost.png)

The number of picks follows from the proven share, and recomputing a tile took
the verifier 74 ms on one CPU core. At the default of 99%, a commitment's
4,414 picks take about 5.4 minutes of one core, and the checks run in parallel
across cores.

Earlier measurements are in this file at
[v0.1.0](https://github.com/pacifai/pouw/tree/v0.1.0).

## Security

The verifier and the beacon trust every client that connects to their
sockets. Run them only where access to the socket is controlled. With
`--tcp`, they listen on 127.0.0.1 unless you pass `--allow-remote`. To
report a vulnerability, see [SECURITY.md](SECURITY.md).

## Further reading

- [CONTRIBUTING.md](CONTRIBUTING.md): layout, build, tests, and rules for
  changes.
- [docs/testing.md](docs/testing.md): what proves that each part works, and
  what is untested.
- [Decision records](docs/decisions/): the design decisions and their costs.
- [patches/](patches/README.md): changes to upstream's code.
- [NEXT_STEPS.md](NEXT_STEPS.md): open work.

## License

[MIT](LICENSE). The upstream code that `patches/` changes is under its own
[ISC license](https://github.com/pearl-research-labs/pearl/blob/master/LICENSE).
