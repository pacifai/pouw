# Patches to upstream

Each patch is a `git diff` against the upstream commit in `patches/UPSTREAM`,
the head of upstream's open pull request for its 8-bit floating-point (fp8)
plugin, pearl-research-labs/pearl#311. `scripts/fetch_upstream.sh` checks out
that commit and applies every patch in name order, for a GPU host and for the
test image, so CI fails if one doesn't apply.

| Patch | What it adds | Protocol | Turned on by | Proof that it works |
|---|---|---|---|---|
| `0004-log-forward-steps` | One log line for each forward pass, with the noisy multiplications of the CUDA graphs that it and its sampling step replayed | Coverage | `MINER_LOG_STEPS=<file>` | `tests/test_plugin_patches.py` writes a log and reads it back. Its hook into vLLM needs a GPU and hasn't run |
| `0006-return-tile-hash` | A function of the proof library that recomputes a tile and returns its hash, or nothing for a tile that the filter ignores. A row whose norm a GPU may round otherwise gives a second hash ([record 0015](../docs/decisions/0015-either-rounding.md)). Other Python threads run meanwhile | CHECK, lines 5 and 7 | Always on | CI builds it, and every opening in the tests goes through it. `tests/test_gil.py` tests the threads |
| `0009-write-tile-hashes` | The multiply kernel writes the hash of every tile, in place of reporting one winning tile, and each layer keeps its last multiplication's quantized activations, their Merkle roots, and the hashes | NOISY_MULTIPLY and COMMIT | `MINER_WRITE_TILE_HASHES=1` | `tests/test_plugin_patches.py` tests what a layer keeps, with stand-ins for the kernels. The kernel's change ran on an H100 at the earlier pin on 2026-12-21, where 30,864 picked tiles recomputed to the hash it wrote. It hasn't run at this pin |
| `0010-set-dense-batch-sizes` | The smallest and the largest batch that run noisy, which upstream fixes at 2,048 and 4,096 rows | NOISY_MULTIPLY | `MINER_DENSE_MIN_ROWS`, `MINER_DENSE_MAX_ROWS` | `tests/test_plugin_patches.py` |
| `0011-add-noise-to-output-layer` | The model's output layer runs noisy, in CUDA graphs of its own at 64 to 1,024 rows, since vLLM multiplies by it outside its graphs ([record 0013](../docs/decisions/0013-cover-the-output-layer.md)) | NOISY_MULTIPLY | `PEARL_NOISY_OUTPUT_LAYER=1` | `tests/test_plugin_patches.py`, with stand-ins for the graphs and for vLLM. It hasn't run on a GPU at this pin |
| `0012-zero-padding-rows` | Zeros in the rows that vLLM adds to a batch to reach its graph's size, which hold what earlier steps left there | CHECK, line 7 | Always on, unless `VLLM_MOE_SKIP_PADDING=0` | `tests/test_plugin_patches.py`, with a stand-in for vLLM's mark on those rows. It hasn't run on a GPU |
| `0013-feed-launches-to-a-committer` | After each forward pass and its sampling step, hands what every layer kept to the function that a setting names, which `src/pouw/gpu_feed.py` provides | COMMIT | `MINER_FEED_LAUNCHES=<module>:<function>` | `tests/test_plugin_patches.py`, with stand-ins for the layers. Its hook into vLLM needs a GPU and hasn't run |
| `0014-keep-small-codes-small` | In a row that one very large activation dominates, the kernel no longer turns the row's smallest codes into its largest ones | NOISY_MULTIPLY | Always on | `tests/test_uneven_rows.py` carries out the changed instructions. The kernel hasn't run on a GPU with it |
| `0015-write-tile-hashes-on-a-b200` | What `0009` does, in the kernel for the B200 and the B300, and the B200's tuning on a B300 | NOISY_MULTIPLY | `MINER_WRITE_TILE_HASHES=1`. The tuning is always on | `tests/test_b200_kernel.py` runs the changed function on a CPU, with stand-ins for the kernel's compiler. It hasn't run on a GPU. `scripts/layer_gpu_test.py` is the test for one |
| `0016-keep-noise-when-keys-change` | The buffer that new keys pass through on their way to the GPU can be written in and out of PyTorch's inference mode. Without it, keys that change between vLLM's first passes and the end of its start turn the noise off in every layer. A layer that stops running noisy also says why | NOISY_MULTIPLY | Always on | `tests/test_plugin_patches.py`, with a stand-in for the GPU |

`0013` and `0015` build on `0009`, and no other patch builds on another. A patch that needs a GPU has to run there again
after any change to it or to the pin.

## What upstream does itself

The pin moved from 2026-11-30 to 2026-12-28. Upstream rebuilt its plugin in
between (pearl-research-labs/pearl#581), which made three patches unnecessary:

| Retired | Why |
|---|---|
| `0003-log-linear-calls` | The plugin adds noise only inside vLLM's CUDA graphs, and keeps a list of the noisy multiplications in each graph. `0004` logs that list |
| `0008-replay-noisy-stages` | Upstream records the four kernels in vLLM's graphs, so none is launched from Python |
| `0010-run-noise-in-vllm-graphs` | As `0008`. Upstream also writes the current keys to the GPU before each forward pass, which the patch left to the committer |

## Notes

**Where noise runs.** Only in a forward pass that vLLM replays from a CUDA
graph. vLLM records graphs for up to 512 rows on an H100 unless
`cudagraph_capture_sizes` says otherwise, and upstream adds noise to a dense
layer from 2,048 rows. With both at their defaults, a dense model runs without
any noise. `scripts/serve.sh` sets both.

**Plain batches.** A batch that runs without noise is multiplied by the noisy
weights, and the noise is then removed. Upstream keeps no plain copy of the
weights unless `MINER_NO_MINING=true`.

**Leaf sizes.** Upstream hashes the activations of batches under about 2^25
values in leaves of 128, 256 or 512 bytes. The verifier takes any of them
([record 0007](../docs/decisions/0007-one-tile-format.md)).

**What `0009` keeps.** One set of buffers for each dense layer, about 10 GB for
Llama 3.1 8B at 8,192 rows. The next forward pass overwrites them, so `0013`
hands them over in between: after `sample_tokens`, since the output layer's are
written in the sampling step, and before the next keys are published.

**The output layer.** `0011` carries over aimir's patch for the earlier
plugin, `0011-prove-output-head` on the branch `codex/packed-qk-hopper`: its
refusals of tied, padded and non-bf16 weights, and batch sizes of the layer's
own. The graphs are new, since upstream now adds noise only inside graphs.

**Which GPUs.** `0009` changes the kernel for Hopper GPUs, such as the H100, and
`0014` the one for the B200 and the B300. A verifier checks one type's tiles
([record 0016](../docs/decisions/0016-gpu-type-setting.md)). Upstream tuned its
kernels for the B200 and not for the B300, and the defaults that a B300 falls
back on can't multiply a batch of 384 rows. With `0014` a B300 runs the B200's
tuning, for every batch size from 64 rows, to which smaller batches are filled
up.

**Mixture-of-experts layers.** No patch touches them, and the verifier refuses
their tiles. Upstream's plugin adds noise to them on a B200 or a B300. In
prefill, from 8,192 rows, it adds noise to the real activations of the first
of an expert layer's two multiplications. In generation, it appends rows of
zeros and a random number to each expert's batch, and only those rows are
noisy and proven.

**The step log.** `0004` wraps internals of vLLM 0.34's model runner, so a vLLM
upgrade can break it. Leave it off for timing runs.

**Too little noise.** One activation that holds about four fifths of a row at an
inner dimension of 14,336 leaves the row with less noise than the filter's
floor. In Llama 3.1 8B this is the first token of a prompt, in the MLP down
projection of the first layers. The GPU hashes such a tile, and upstream's
quantization raises an error before the filter runs. `0006` returns no hash for
it, as for every tile that the filter ignores, so one such row doesn't void an
honest commitment.

The model still uses that row's product. Upstream replaces the smallest codes
of each row by smaller ones, whose exponent it derives from the row's noise. For
such a row the exponent is -1, and the kernel kept its low four bits, which make
15, the largest. The product was then many times too large. `0014` stops the
exponent at 0, as upstream's CPU code for the weights has done since
pearl-research-labs/pearl#574. No other row changes, so no hash that the
verifier recomputes does either.

## Changing a patch

Check out the pinned commit, apply the patches, and edit the code. Then save
only the files that the patch changes, with
`git diff -- <its paths> > patches/<name>.patch`. To move the pin, change
`patches/UPSTREAM`, check that every patch applies, and rerun the tests and a
GPU session.

## Archive

`patches/archive/` keeps patches that v0.2.0 doesn't use. Nothing applies
them. The earlier pin is `9785d90bd4d98a52b804d4438328bff6d6ebfc1d`, of
2026-11-30, which the GPU results in the README ran on.

| Patch | What it did | Applies to |
|---|---|---|
| `0001-release-gil-in-proof-trees` | Built the lottery's proofs with other threads running. Proposed as pearl-research-labs/pearl#473 | Upstream's 7-bit plugin, at `d7c517d267f10f5bcbbdc366f3e603942f9a5ab5` |
| `0002-send-gpu-id` | Sent the GPU's self-reported ID | The earlier pin |
| `0003-log-gemm-shapes` | The 7-bit form of `0003-log-linear-calls` | As `0001` |
| `0003-log-linear-calls` | Logged each call to a linear layer | The earlier pin |
| `0005-skip-proof-self-check` | Sent the lottery's proofs without checking them first | The earlier pin, after `0002` |
| `0008-replay-noisy-stages` | Recorded the four kernels of a noisy multiplication and replayed them | The earlier pin |
| `0010-run-noise-in-vllm-graphs` | Ran noisy multiplications inside vLLM's graphs | The earlier pin, after `0003`, `0008` and the `0009` of commit `db952d7` |
