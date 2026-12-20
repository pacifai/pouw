# Packed query–key products on Hopper

Start with the [integration guide](INTEGRATION.md) to choose coverage,
compare accuracy and time, or try the long runner. The
[Hopper review guide](FULL_COVERAGE.md) covers the kernels, verifier and
long-context prefill and decode experiments.

The [integrated prefill experiment](INTEGRATED.md) adds proof-enabled
probability–value products, dense projections and the full output head.
The [per-request benchmark](VLLM_REQUESTS.md) runs these operations in
vLLM at batch 16 with one prefill and eight decode steps.
The [profile](REQUEST_PROFILE.md) times both phases with CUDA graphs
and overlapped dense input loads.
The [five-way comparison](REQUEST_FIVE.md) measures actual mining coverage
and accuracy alongside prefill and decode latency.
The [Hadamard comparison](ROTATION_AB.md) varies which operands are
rotated while covering every scheduled model matrix product.
The [Hopper kernel comparison](REQUEST_KERNEL_AB.md) tests Pearl's dense
kernel with per-request keys and fused attention preparation and correction.
The [Blackwell comparison](PEARL_REPRO.md) tests the public plugin on
short and long requests with dense and mixture-of-experts models.
The QK timings below apply only to the earlier experiments.

This experiment measures the cost of using a proof-enabled query–key (QK)
product in every attention layer of Llama 3.1 8B Instruct. At batch 32,
128-token prefill took 138.17 ms with all three kernel changes, 122.79 ms
with ordinary BF16 attention and 117.88 ms with folded BF16 attention.
See the [H100 measurements](PREP_SWEEP.md) for all six batch sizes,
including accuracy, the two baseline comparisons and the scope of the checks.
The [graph and projection study](GRAPH_AB.md) retimes that combined path
alongside direct graph buffer writes and fused correction projections.
The [batch-16 comparison](FACTORIAL.md) measures stream overlap, centering
during packing, optional diagnostic buffers and a separate causal tile grid.

The experiment uses local diagnostic jobs. It makes no submissions or claims
about remote acceptance, device utilization or the rest of the model.
[Complete matrix coverage](../docs/decisions/0013-full-matrix-coverage.md)
remains a separate requirement for serving.

## Causal prefill and verification

[CausalPrefill](causal_prefill.py) uses the masked kernel for all 32 layers
of a batch of 16 unpadded, 128-token prefills. It overlaps correction
preparation with the authenticated multiplication and centers keys during
packing. Pass folded and position-transformed Q and K and unexpanded V in
token-major order. Consume each output before reusing the graph. The
adapter snapshots encoded operands and hashes for the later openings.
An existing direct-buffer graph can call `capture(layer, planes, hashes)`
before replay instead. A missing or repeated layer fails the commitment.

The [verifier](../docs/decisions/0015-qk-compute-budget.md) derives the tile
grid from the fixed layout. The prover commits both operands and the
retained tile hashes before sampling. The verifier needs no reference copy
of Q or K. Use these settings in the TOML file passed to `python -m pouw verify`
to allow one batch of 16 sequences across 32 layers.

```toml
committed_tiles = true
qk_batches = 1
qk_products_per_batch = 512
```

The default allowance is zero. All jobs and GPU IDs share one allowance
per verifier process. An accepted QK commitment spends one batch even if
the prover abandons it. A restart resets the allowance. The prover uses
`prefill.committer().commit_params()` for `commitTiles` and the same
committer's `openings(picks)` for `openTile`. The normal serving launcher
does not submit these calls automatically.

`summarize` includes QK in total compute and reports declared-weight credit
separately. Compatible training products could earn QK credit. The verifier
checks the amount of work without establishing its origin or purpose.

| Per batch across all layers | Count |
|---|---:|
| Retained proof tiles | 98,304 |
| Omitted proof tiles | 32,768 |
| Multiply-adds at unmasked positions | 17,314,086,912 |
| Masked multiply-adds inside retained tiles | 8,455,716,864 |
| Total retained multiply-adds before the sampling discount | 25,769,803,776 |
| Omitted multiply-adds, excluded from credit | 8,589,934,592 |

CPU replays checked the first 16 sequences of the pinned H100 capture.
The replay harness checked the archived full records before projecting
them onto the causal grid. The exhaustive replay matched all 98,304
retained tiles. In the compute-only replay, 4,414 draws produced 4,329
distinct openings. All passed. The statistical discount left about 25.51
billion credited multiply-adds, with a conservative bound of 17.06 billion
at unmasked positions. The local verifier spent about 29 seconds checking
the openings. The base64 proofs totaled 498 MiB. These measurements used historical
jobs with simulated timestamps. The earlier H100 forward timings exclude
snapshotting, opening proofs, verification and transport.

## Packing

Each token has 32 query heads and eight key heads, each 128 elements wide.
The [proof parameters](https://pearlresearch.ai/Pearl_Whitepaper.pdf#page=7)
require an inner dimension of at least 1,024. For each query index within
a group, concatenate one head from each of the eight groups. Concatenate
the corresponding keys in the same order. A sequence of 128 tokens gives
a 512 × 1,024 matrix multiplied by a transposed 128 × 1,024 matrix.

[The GPU kernel](wgmma.py) keeps the eight partial products for attention
and adds them in the order required for the aggregate proof. A tile is a
4 × 64 block of this aggregate. The verifier checks each tile against the
committed inputs. It does not check the per-head readout. The model uses
the recovered scores in [causal softmax and the value product](fused_readout.py).

[The optimized path](optimized.py) fuses packing with scaling and
quantization, batches commitments, and batches rank-32 noising. Each
sequence keeps separate commitment trees and row numbering. The benchmark
requires exact agreement with the original proof path on the measured
inputs, including the output logits. It aborts on a missing layer or a
disagreement. None of these paths changes the serving default.

## Rotation and eligibility

[The folded path](fold_ab.py) precomputes rotated projection weights
and applies the corresponding change of basis to rotary position maps.
For a rotation R and position map P, the transformed map is Rᵀ P R.
Centering subtracts the same key mean from all positions. This is a
fixed-length prefill experiment. Future keys can affect earlier scores
through rounding, so decode requires separate tests.

Removing rotation lost 4.09% of useful causal QK work in the earlier
one-to-eight sequence comparison. The [aligned-input control](fold_controls.py)
also produced 256 rejected tiles out of 256 for each tested rotation choice.
The policy can reject every tile on some inputs. This observation does
not demonstrate a cheap way to produce accepted work.

The [cache experiment](incremental.py) treats an immutable key prefix and
a mutable tail as separate products. Prior decode tests included policy
rejections and a batch-8 failure at 2,048 keys. The prefill results do not
extend to those cases.

## Reproduction

Run from the repository root with the [CPU test image](../CONTRIBUTING.md#build-and-test).
The packed tests need the patched upstream sources on the import path.
Rebuild the image after changing patches. Use `tests packed_attention`
in place of `packed_attention` below to include the main verifier suite.

```sh
docker run --rm --network none -v "$PWD":/work -w /work \
  -e PYTHONPATH=/work:/work/src:/opt/upstream/miner/miner-base/src:/opt/upstream/miner/vllm-miner/src \
  -e PEARL_GEMM_SOURCE=/opt/upstream/miner/pearl-gemm/src/pearl_gemm/mixed_gemm \
  -e RAYON_NUM_THREADS=2 -e OMP_NUM_THREADS=2 \
  pouw-local python -m pytest -q packed_attention
```

Inspect the GPU plan offline. Planning reads no credentials and rents no GPU.

```sh
python3 packed_attention/run_pod.py plan --benchmark-arg=--suite=prep-sweep \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1 \
  --max-hours=0.60 --max-gpu-price=4.40
```

On a prepared H100 host, use the environment from the plan. It installs
the pinned plugin, ninja and accelerate, and downloads
`unsloth/Meta-Llama-3.1-8B-Instruct` at the revision above to `/root/model`.
With the plugin environment active and the repository at `/root/pouw`, run

```sh
export PYTHONPATH=/root/pouw/src:/root/pouw:/opt/upstream/miner/vllm-miner/src
export CUDA_HOME=/usr/local/cuda
python -m packed_attention.benchmark --suite=prep-sweep --model /root/model --out /root/runs/packed
```

Use `--suite=graph-ab` in place of `--suite=prep-sweep` in the plan and
benchmark commands to run the graph and projection comparison.
Use `--suite=factorial` for all 16 batch-16 combinations and both controls.

Analyze a single completed JSONL file from the repository root with
`python3 -m packed_attention.analyze_prep_sweep path/to/measurement.jsonl`.
The analyzer writes summary and per-round CSV files beside its input.

## Replay reference

[The regression vectors](replay_vectors.json) contain the public job,
token hashes and 32 × 32 SHA-256 digests of opening records. Every record
in this reference passed CPU verification of all 256 tiles. Batches 4
through 32 reuse this earlier replay only if the layer, sequence, prompt
and record digest match. The other two batches run fresh CPU checks.
A new job, model revision or changed record needs a fresh replay.

To check the reference independently on the same pinned host, run
`python -m packed_attention.scale_capture` once with a fresh
`/root/scale-export` destination. The command creates that directory.
Then run the CPU replay over its exported operands.

```sh
python -c 'from packed_attention.scale_replay import run; run("/root/scale-export")' > /root/runs/replay.jsonl
```

Compare each replay entry's `sha256` with the digest at
`opening_sha256[layer][index]` and require all 256 tiles to match.
The checked-in hashes support regression testing. They cannot replace
independent verification of new work.

To reproduce the two causal replays, use the same full archive. The first
command exhaustively verifies the required tiles. The second tests the
commitment and sampled openings in process with a historical job.

```sh
python -m packed_attention.scale_replay /root/scale-export --causal-only --sequences 16 --workers 4
python -m packed_attention.committed_replay /root/scale-export
```
