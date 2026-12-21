# Contributing

This guide covers the repository layout, the build and tests, and the rules
for changes. The [README](README.md) describes what pouw is.

## Layout

The [integration guide](packed_attention/INTEGRATION.md) covers the offline
preview, prepared-host smoke test and measured tradeoffs. The
[Hopper review guide](packed_attention/FULL_COVERAGE.md) maps the short
kernel comparison, long profile, paired replay and full-coverage experiments
to their entry points and verifier rules.
The [long benchmark options](packed_attention/FULL_COVERAGE.md#choose-which-products-to-cover)
select proof coverage and the inference output path. The independent
[ledger reader](scripts/long_verification/verify.py) reconstructs selected
work from the schedule, including [independent commitments](packed_attention/FULL_COVERAGE.md#independent-commitments).
Its CPU tests run with the other `packed_attention`
tests.

The package follows the protocol. `setup` holds what the verifier fixes
before serving starts, `verifier` issues jobs and checks proofs, and `prover`
is the honest CPU prover. `upstream` is the only code that imports upstream's
proof library, and translates its mining terms into the protocol's. The demo's
runs build on the core in `cheats` and `record`, and the core never imports
them.

| Path | Contents |
|---|---|
| [`scripts/long_verification/`](scripts/long_verification/) | Reconstruct the long workload, check its accounting, summarize numerical rejections and compare proof delivery limits on instrumented split ledgers |
| [`packed_attention/`](packed_attention/README.md) | Local attention experiments, CPU regressions, [batch-16 prefill](packed_attention/INTEGRATED.md), [per-request vLLM](packed_attention/VLLM_REQUESTS.md), [five-way Hopper comparison](packed_attention/REQUEST_FIVE.md), [Hadamard rotations](packed_attention/ROTATION_AB.md), [Hopper kernel comparison](packed_attention/REQUEST_KERNEL_AB.md), [long Hopper serving](packed_attention/REQUEST_LONG.md) and [Blackwell serving comparison](packed_attention/PEARL_REPRO.md) |
| `src/pouw/cli.py` | The single entry point, `python -m pouw <command>` |
| `src/pouw/json_rpc.py` | The JSON-RPC client and server shared by the verifier and the relay |
| `src/pouw/upstream/calls.py` | The plugin's two calls, and a job as it travels over the socket |
| `src/pouw/upstream/job_header.py` | A job as upstream reads it: a header that carries the random value, and the headers that key the weight side |
| `src/pouw/upstream/encoding.py` | Weights as the fp8 plugin commits them: 8-bit codes, a scale per 8 values, and their Merkle roots |
| `src/pouw/upstream/target.py` | The target, its compact encoding, and a tile's chance to win |
| `src/pouw/upstream/proofs.py` | The GPU prover's proof format, a proof's decoding and verdict, and the prover's side of building one |
| `src/pouw/upstream/known_weights.py` | Experimental transport that omits known weight leaf bytes and restores an ordinary proof before verification |
| `src/pouw/upstream/attention_*.py` | Experimental attention layout and dynamic-operand GPU adapters; no serving registration or remote work credit |
| `src/pouw/setup/declared_weights.py` | The declared weights, encoded as the plugin commits them and fused as vLLM holds them, and their Merkle roots |
| `src/pouw/setup/protocol_settings.py` | The win probability, the job and weights-key intervals, the maximum job age, and GPU attribution |
| `src/pouw/setup/checkpoint_download.py` | Downloads single tensors from a checkpoint on Hugging Face |
| `src/pouw/verifier/jobs.py` | Jobs and the issuer that hands them out |
| `src/pouw/verifier/checks.py` | The five checks, and the work an accepted proof stands for |
| `src/pouw/verifier/service.py` | Answers the plugin's calls, and logs each verdict |
| `src/pouw/verifier/commitments.py` | Committed tiles: commitments, the picks their hashes make, and openings of picked tiles |
| `src/pouw/verifier/packed_qk.py` | Fixed 128-token causal tile geometry and work counts for packed query–key products |
| `src/pouw/prover/packed_qk.py` | Commits the retained query–key hashes and sends full openings of both dynamic operands |
| `src/pouw/hash_tree.py` | The Merkle tree over a job's tile hashes |
| `src/pouw/verifier/summary.py` | Verdict counts and estimated work from a verifier log |
| `src/pouw/prover/cpu_prover.py` | The CPU prover, for the tests and local runs. The GPU prover is upstream's vLLM plugin |
| `src/pouw/cheats/` | One class per cheat, and the relay that sends them |
| `src/pouw/record/` | The recorder, the session file, the changed model, and the coverage report |
| `tests/` | Tests |
| `scripts/` | Shell scripts: upstream's checkout, and the GPU host's setup, one run, a session's three runs, and the coverage runs |
| `scripts/benchmark_known_weights.py` | CPU measurements of proof transport size and restoration cost |
| `scripts/benchmark_proof_rpc.py` | Paired CPU measurements of encoding, socket submission, verification, and acknowledgement |
| `scripts/benchmark_serving_ab.py` | Plans, runs, and summarizes controlled GPU serving comparisons on an existing host |
| `scripts/analyze_serving_ab.py` | Compares paired serving results and shape-matched proof measurements |
| `scripts/smoke_full_attention.py` | Local-only attention kernel correctness and timing diagnostics on an already authorized Hopper host |
| `runpod/record.py` | Rents an H100, records a session, and releases the pod |
| `patches/` | Changes to upstream's code, including its vLLM plugin, the GPU prover |
| `docker/` | The image that builds upstream's proof library and Python packages, and runs the tests |
| [`docs/benchmarks/2026-12/`](docs/benchmarks/2026-12/README.md) | Inference measurements, experiment revisions and offline consistency checks |
| `docs/decisions/` | Architecture decision records |
| `.github/` | The CI workflow, which builds the test image and runs the tests and the linter, and the code owners |

## Commands

| Command | Action |
|---|---|
| `verify` | Issue jobs and check every proof |
| `prove` | Send proofs from the CPU prover |
| `relay` | Pass calls to the verifier, and send cheated copies of real proofs |
| `session` | Check recorded runs again and write the session file |
| `summarize` | Count a verifier log's verdicts and the work they imply |
| `coverage` | Break a run's multiply-adds down by operation, and by what covered them |
| `fetch-tensors` | Download single tensors from a Hugging Face checkpoint |
| `changed-model` | Copy a checkpoint with one weight changed in every declared matrix |

`python -m pouw <command> --help` lists each command's options. `verify` and
`relay` read the protocol settings from one TOML file, passed with
`--settings`, so the relay's late cheat waits for the maximum age the verifier
enforces. A key left out keeps its default:

| Key | Default | Meaning |
|---|---|---|
| `win_probability` | `1e-9` | Chance that one of the GPU prover's tiles wins. Each accepted proof then stands for about 10¹⁵ multiply-adds |
| `target_k` | `4096` | Inner dimension the target is set for |
| `job_interval_s` | `5.0` | Seconds between new jobs |
| `max_job_age_s` | `15.0` | Oldest job a proof may use, in seconds |
| `weights_key_interval_s` | `300.0` | Seconds between new weights keys, which seed the weight side's noise |
| `attribute_gpus` | `false` | Give each self-reported GPU ID its own jobs |
| `tensor_parallel` | `1` | GPUs that vLLM splits each weight matrix across |
| `committed_tiles` | `false` | Have the prover commit to every tile's hash, and the commitment's hash pick the tiles to open |
| `picks_per_commitment` | `4414` | With committed tiles: draws that pick the tiles a commitment opens ([ADR 0010](docs/decisions/0010-picks-per-commitment.md)) |
| `qk_batches` | `0` | Number of compute-only packed QK commitments allowed per verifier process across all jobs and GPU IDs. Requires committed tiles ([ADR 0015](docs/decisions/0015-qk-compute-budget.md)) |
| `qk_products_per_batch` | `512` | Exact product count per QK commitment, from 1 to 1,024. The default covers 16 sequences across 32 layers |

## Build and test

Everything except the GPU runs in Docker:

```bash
docker build -t pouw-local -f docker/Dockerfile .
docker run --rm -v "$PWD":/work pouw-local python -m pytest -q
```

`tests/test_real_weights.py` needs four tensors from the real checkpoint and
skips itself without them. The README's commands fetch them.
The default suite includes [long runner tests](tests/test_long_integration.py)
for offline planning, argument validation and retry behavior. The separate
packed suite also tests product routing and the offline ledger reader.

The serving experiment is described in `docs/decisions/0012-serving-ab.md`.
`python scripts/benchmark_serving_ab.py plan` only prints a plan. Its `run`
action needs a prepared GPU host. `runpod/record.py --benchmark-ab compact`
rents a pod for that experiment; its `--max-gpu-price` option refuses quotes
above the supplied hourly GPU price, before renting. Storage is separate.

`docs/decisions/0013-full-matrix-coverage.md` tracks strict complete-coverage
work. `--require-full-coverage` makes the serving harness fail on any missing,
ordinary, excess, or unsupported modeled multiplication; the analysis keeps
that audit result. The audit does not implement attention proofs or turn log
records into authenticated evidence. Experimental attention adapters remain
unregistered until their protocol scope and GPU validation are complete.

The [packed attention guide](packed_attention/README.md#reproduction) describes its separate
CPU tests, which also import the pinned plugin source. To run both suites
in that image, use `python -m pytest -q tests packed_attention` with the same
environment. The GPU tests are opt-in.
The [long serving path](packed_attention/FULL_COVERAGE.md#what-runs-in-the-long-suites)
checks captured GPU launches against eager results before serving.
On a prepared Hopper host, `PACKED_FULL_ROWS_GPU_TEST=1 python -m pytest -q
packed_attention/test_full_rows.py` also checks fused row handling in isolation.
The [causal prefill tests](packed_attention/README.md#causal-prefill-and-verification)
also support exhaustive and sampled CPU replay of the archived 128-token inputs.

To run the verifier and the CPU prover as separate processes inside the
image:

```bash
mkdir -p runs && echo "win_probability = 0.02" > runs/local.toml
python -m pouw verify --weights data/llama-sample.safetensors --settings runs/local.toml --log runs/local.jsonl &
python -m pouw prove --weights data/llama-sample.safetensors \
  --matrix model.layers.0.self_attn.o_proj.weight --proofs 3
```

### GPU

Upstream's kernels require a Hopper GPU, such as an H100, and a driver that
supports CUDA 13. `uv run runpod/record.py` rents one and runs everything. To
work on a pod by hand, copy the repository to `/root/pouw` and run:

```bash
bash /root/pouw/scripts/setup_pod.sh     # builds upstream and downloads the model
bash /root/pouw/scripts/run_e2e.sh       # one run: the verifier, vLLM, and a benchmark
```

`run_e2e.sh` reads its settings from environment variables, listed at its top.
`NO_MINING=1` runs plain inference, and `MINER_SKIP_BLOCK_SUBMISSION=true`
runs the noisy multiplication without sending proofs. The first run on a pod
compiles kernels, so its time is not comparable with later runs.

## Rules

- Change upstream's code only through `patches/`. Each change is a `git diff`
  against the pinned commit, saved with a numbered name and described in
  `patches/README.md`. Keep patches small, and leave the proof format and the
  verify function unchanged.
- Move the upstream pin deliberately. `patches/UPSTREAM` holds the commit
  that `docker/Dockerfile` and `scripts/setup_pod.sh` build. To move it,
  change that file, check that every patch applies, and rerun the tests.
- Credit Pearl Research Labs in the README only. Elsewhere, call their code
  *upstream*, or name the part: the plugin, the gateway, the verify function.
- Use *prover*, not *miner*, for the GPU that does the work. Mining terms stay
  only in upstream names, such as `getMiningInfo`.
- Version the session file. The demo site reads it, so change `FORMAT` in
  `src/pouw/record/session.py` whenever its shape changes.
- Keep data out of git: checkpoint tensors in `data/`, run logs in `runs/`,
  and session files in `results/`.
- Compare times only within one session. Pods differ in speed.
- Report results as measured, including cheats that pass and mixed results.
- When an item in `NEXT_STEPS.md` ships, delete it there and record the result
  in the README or a decision record.
