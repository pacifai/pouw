# Long Llama serving on Hopper

Compare the pinned Pearl FP8 plugin, with mining disabled and enabled,
to native BF16 and two runs of the optimized dense implementation. Each
run submits 24 Llama 3.1 8B Instruct requests together. The prompts have
8,192 tokens and full runs request 1,024 outputs, ignoring EOS. The prompt
hashes can be checked against [the B200 run](PEARL_REPRO.md).

The stock run counts every eligible projection for which the plugin
returns no mining output. A separate control waits for an available
completion and winner-check slot whenever the plugin would decline for
that reason. It retries the slot acquisition before launching that
projection. Both paths use the stock limits and kernel. Logs separate
slot pressure from the number of projections actually declined.

The four projections in each of 32 layers are the joint query, key and
value projection, attention output, joint MLP gate and up, and MLP down.
The optimized runs use the same model weights, with Hadamard transforms
on all four. The matched run activates them for scheduled steps of at least
1,024 rows, including any decode rows in those steps. The dense run also
activates them for every smaller step. Both keep native FlashAttention and
the vocabulary head. Causal attention and the output head count as useful
work in all denominators.

## Measurements

Use the wall time of a separate one-output call for pure prefill. For
decode, use the mean time of engine steps serving all 24 requests with
exactly one decode input each, measured inside the full generation.
Mixed steps and partially drained batches have separate times in the
logs. Total elapsed time covers the full generate call on token IDs.
Do not sum measurements from the two calls. Timings include routing
instrumentation and exclude startup, weight preparation and compilation
after warmup.

Each phase gets the multiply-accumulate count of its actual input rows
on successful PoUW paths, even on mixed steps. Padding and fourfold
replication at decode earn zero additional coverage. The stock plugin
must launch with hit detection enabled. The optimized version must
execute the expected projections in order with the corresponding
per-request digest arrays. It uses 128-row blocks within each request
and prompt chunk. It repeats the last row to fill partial blocks and
uses independent four-row statements for decode tokens. Decode uses
a CUDA graph per projection, with 32 physical request slots.
This is a fixed-job kernel benchmark. Digest buffers are reused and
the run does not open, transmit or independently verify every proof.

Each accuracy run feeds the same next token after saving the model's
prediction. The harness checks the actual inputs and the returned
continuations against the token fixture. It scores the last prompt
position and each of 1,023 decode positions per request. The prose
fixture repeats, making it a numerical diagnostic with limited ability
to measure general language quality.

## Reproduction

```sh
python3 packed_attention/run_pod.py plan \
  --gpu 'NVIDIA H100 80GB HBM3' --max-hours=0.79 --max-gpu-price=4.40 \
  --retry-minutes=8 --setup-max-minutes=12 \
  --benchmark-arg=--suite=request-long \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1 \
  --out packed_attention/runs/long-h100 --env-file .env
```

After approval, use `uv run --script packed_attention/run_pod.py run`
with the same options and `--yes`. Use a fresh output directory. The
runner bounds setup, measurement, retrieval and retries together.
Only complete roles can be reused on the same pod after a retry.
