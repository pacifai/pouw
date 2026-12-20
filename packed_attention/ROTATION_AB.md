# Hadamard rotations during batch-16 inference

The `request-rotation` suite uses the [per-request vLLM experiment](VLLM_REQUESTS.md)
on Llama 3.1 8B Instruct. A Hadamard rotation mixes the coordinates on the
shared axis of two matrices before quantization. Using the matching transform
on both operands preserves their product in exact arithmetic. Here it can
change quantization error and the distribution of values seen by Pearl.

| Configuration | MLP down | Other linear layers and head | Query × key | Probability × value |
|---|---|---|---|---|
| `all` | Yes | Yes | Yes | Yes |
| `down` | Yes | No | No | No |
| `down_attention` | Yes | No | Yes | Yes |

The yes and no entries specify where to rotate. All three configurations
run every model matrix product through the same commitment, noising,
multiplication, hashing and correction code. The down-only configuration also
omits the two-point rotation between the two decode blocks of probabilities
and values. It adds their outputs directly. All three keep the same key
centering, query/key/value channel permutation, per-group scaling, padding,
causal mask, challenge schedule and upstream acceptance checks.

## Running the comparison

Use the same setup as [the five-way comparison](REQUEST_FIVE.md). Review
the plan before renting. The plan command does not acquire a GPU.

```sh
python3 packed_attention/run_pod.py plan \
  --gpu 'NVIDIA H100 80GB HBM3' --max-hours=1 --max-gpu-price=4.40 \
  --retry-minutes=5 --setup-max-minutes=12 \
  --benchmark-arg=--suite=request-rotation \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1 \
  --out packed_attention/runs/rotation --env-file .env
```

After rental approval, use `uv run --script packed_attention/run_pod.py run`
with the same flags and `--yes`. Select a new output directory for each run.

## Measurements and checks

Each configuration has a separate block of eight timed generations per path.
The harness alternates native BF16, CUDA graph and eager execution with the
reverse order. It checks the same 16 prompts and the native predictions
throughout. Report the median prefill step and the median of each run's
mean time over eight decode steps. Each step advances the whole batch.
The total also includes request setup and the return of generated tokens.
Weight preparation, graph capture, validation and CPU opening replay are
outside the timed calls. Accuracy uses held-out next tokens with identical
input histories, separately from greedy timed generation.

Every measured proof run must match its eager reference on logits, keys,
tile hashes, encoded inputs and packed attention totals. The harness rejects
missing products and malformed evidence. For the subsequent audit it regenerates
one greedy trace per configuration and requires the same SHA-256 digest of
logits, keys and tile hashes. After timing, it draws one random seed to match
the dense audit coordinates across configurations.

An opening supplies the data needed to independently recompute the hash of
a small output block, called a tile. A tile is eligible if the upstream rule
returns a hash. The audit compares that hash with the GPU result. An invalid
opening or hash discrepancy stops the run. A policy rejection is counted and
reported, so the other configurations can still be evaluated. The audit
checks every live attention tile, one random dense tile per request, product
and step, and extra tiles for corrected weight columns. A pass on the dense
sample does not establish eligibility for every dense tile or arbitrary
inputs. This diagnostic never awards work credit.
