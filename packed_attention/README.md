# Packed query–key products on Hopper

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
The packed tests need the pinned plugin's Python sources on the import path.

```sh
docker run --rm --network none -v "$PWD":/work -w /work \
  -e PYTHONPATH=/work:/work/src:/opt/upstream/miner/vllm-miner/src \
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
