# 0013: Noise on the output layer, in graphs of its own

**Status:** accepted. It ran on H100s at the pinned upstream version on
2026-12-30, in `scripts/gpu_test.py`

## Context

The output layer (`lm_head`) turns the last hidden state into one score for
each token of the vocabulary. It multiplies by a weight matrix like the
layers below it, so the protocol covers it. Upstream's plugin leaves it out
for two reasons that are not the protocol's:

- vLLM builds it as an embedding layer, and the plugin takes linear layers.
- vLLM multiplies by it in its sampling step, outside its CUDA graphs. The
  plugin adds noise only inside a graph.

## Decision

`patches/0011` gives the layer the plugin's own noisy multiplication, and
records it in small graphs of its own, one for each batch size from 64 to
1,024 rows. The layer multiplies one row for each request that a forward pass
samples for. A batch is padded with zero rows to the next size, as the other
layers' batches are. It is off unless `PEARL_NOISY_OUTPUT_LAYER=1`, which
`scripts/serve.sh` sets.

The verifier declares `lm_head.weight` beside the layers' matrices, in the
same format.

With the option on, a server refuses to start if the layer can't run noisy:

- Its weights are the embeddings' (tied), or aren't bf16.
- vLLM pads the vocabulary to a multiple of 64 with rows of zeros. The padded
  matrix is not the checkpoint's.
- `head_dtype` asks for scores in another type than bf16.

## Evidence

- `tests/test_check.py`: a tile of a matrix of Llama 3.1 8B's size, 128,256 by
  4,096, is committed, opened and recomputed. A batch of one request is
  credited.
- `tests/test_declared_weights.py`: the matrix is declared, and cut along its
  outputs for tensor parallelism.
- `tests/test_plugin_patches.py`: batch sizes, padding, splitting of large
  batches, and every refusal above, with stand-ins for CUDA graphs and vLLM.
- [docs/testing.md](../testing.md) lists what only a GPU can show.

An earlier version for upstream's older plugin ran on an H100 in December
2026, on the branch `codex/pouw-full-coverage`
([its record](https://github.com/pacifai/pouw/blob/codex/pouw-full-coverage/docs/decisions/0013-full-matrix-coverage.md)).

## Consequences

- In a dense model, noise can now cover every multiplication by a weight
  matrix. What it leaves out is attention, which multiplies activations by
  each other, and work without a matrix product: table lookups in the
  embeddings, and normalization weights, which multiply element by element.
- Tokens are sampled from the 8-bit noisy product in place of the bf16 one,
  which changes some choices. How many needs a measurement.
- By arithmetic, for Llama 3.1 8B: up to 1,024 rows of scores, 263 MB, stay
  reserved on the GPU, and the layer's 8-bit and noisy weights take about 1.2
  GB there in place of 1.05 GB.
- A committer reads the layer's hashes after the sampling step, not after the
  forward pass. A request for the log-probabilities of its prompt multiplies
  by the layer several times in one step, and only the last is kept.
- The verifier holds the matrix too, 0.66 GB for Llama 3.1 8B.

## Alternatives considered

- Compute the scores inside vLLM's own graphs. It would need changes to each
  model's code, and would compute scores for every token of a prompt.
- Launch the noisy multiplication outside a graph. Its four kernels would
  start from Python, a delay that upstream removed from the other layers.
