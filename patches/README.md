# Patches to upstream

Each `.patch` file is a `git diff` against the pinned upstream commit, which
`patches/UPSTREAM` holds, with paths relative to the upstream repository
root. `scripts/fetch_upstream.sh` checks out that commit and applies every
`*.patch` file in name order. `docker/Dockerfile` and `scripts/setup_pod.sh`
both run it before building.

To change a patch, check out the pinned commit, apply the existing patches,
and edit the code. Then save only the files that patch changes, with
`git diff -- <its paths> > patches/<name>.patch`. A diff of the whole tree
would also hold the other patches, and `git apply patches/*.patch` would then
fail. To move the pin, change `patches/UPSTREAM`, check that each patch still
applies, and rerun the tests.

The pin is the head of upstream's open pull request for its 8-bit
floating-point (fp8) plugin, pearl-research-labs/pearl#311.

## 0002-send-gpu-id.patch

Lets the vLLM plugin send its GPU's UUID, the unique ID the driver assigns
each GPU, in `getMiningInfo`, so a verifier with `attribute_gpus = true` in its
settings file gives each GPU its own jobs. It is off by default; set
`MINER_SEND_GPU_ID=true` to enable it. The ID is self-reported, so the patch
is a proof of concept for per-GPU jobs; see ADR 0005. The patch changes three
files in `miner/miner-base`.

The plugin reads the UUID once, when a vLLM worker starts the plugin's
runtime after binding its GPU, and sends it with every job request from that
worker. With several GPUs, each worker process reports its own.

With tensor parallelism, each GPU holds a shard of each matrix, and the
verifier needs `tensor_parallel` set to the number of GPUs.

The UUID is whatever the driver reports, and nothing signs it, so a dishonest
host can fake it. Upstream's own gateway rejects the extra parameter, so use
this setting only with this repository's verifier.

## 0003-log-linear-calls.patch

Lets the vLLM plugin log every call to a linear layer it serves. When
`MINER_LOG_GEMM_SHAPES` names a file, the plugin appends one JSON line per
call: the time, the activation rows `m`, the weight matrix's `n` and `k`, and
the outcome. The outcome is `noisy` when the call ran the noisy
multiplication, with `rows` giving the batch size the plugin padded `m` up
to. Otherwise it is the plugin's reason for the plain multiplication:

| Outcome | The plugin's reason |
|---|---|
| `small_batch` | Fewer rows than its minimum, 1,024 |
| `large_batch` | More rows than its largest batch size |
| `completions_in_flight` | Too many earlier noisy calls still wait for their results to be read back |
| `winner_checks_in_flight` | Too many earlier winning tiles are still being checked |
| `job_changed` | The job changed since the layer prepared for it |
| `kernel_not_ready`, `no_job`, `device_cooldown`, `out_of_memory`, `launch_failed`, `launches_suspended`, `graph_setup`, `graph_capture`, `layer_not_mineable`, `mining_off` | Start-up, shutdown, and failure states |
| `launch_declined` | None of the above was recorded |

It buffers lines and writes them 4,096 at a time. Without the variable, it
does nothing.

Proofs cover only the calls that ran noisy. `python -m pouw coverage` reads
this log to say why the rest didn't, and the session file reads it for each
run's noisy and proven shares. Leave it off for timing runs, since it adds a
Python call and file writes per linear call. Calls replayed from a CUDA
graph don't run Python, so they aren't logged.

## 0004-log-forward-steps.patch

Lets the vLLM plugin log every forward pass. When `MINER_LOG_STEPS` names a
file, the plugin wraps vLLM's GPU model runner and appends one JSON line per
forward pass: the time, the tokens and padded tokens, the requests, the
query-key pairs that attention computes, and the CUDA graph mode (`NONE`,
`PIECEWISE`, or `FULL`). A CUDA graph is a recorded sequence of GPU kernels
that vLLM replays without running Python. The line comes from vLLM's
scheduler output, so it covers passes replayed from a graph, which
`patches/0003` misses. Without the variable, it does nothing.

The patch adds `vllm_miner/step_log.py` and a few lines to `plugin.py`. It
wraps internals of the model runner that vLLM 0.28 uses by default
(`vllm.v1.worker.gpu.model_runner`), so a vLLM upgrade can break it;
`scripts/record_coverage.sh` stops if the log stays empty.

## 0005-skip-proof-self-check.patch

Lets the vLLM plugin send each proof without first running upstream's verify
function on it. It is off by default; set `MINER_SKIP_PROOF_SELF_CHECK=true`
to enable it. The plugin's check runs inside vLLM's engine process with
Python's lock held, and this repository's verifier runs the same function on
every proof anyway. With the check skipped, the plugin also sends the
winning tiles that upstream's acceptance rule rejects, about 1 in 100, and
the verifier rejects them. The patch builds on 0002, which touches the same
files.

On one H100 on 2026-12-03, with 200 prompts of 2,048 tokens sent at once,
runs with the check sent 68, 72, and 73 proofs in 36.9 s, 39.3 s, and 37.9 s,
and runs without it sent 94, 90, and 78 in 31.0 s, 29.1 s, and 28.7 s,
against 10.0 s with no proofs. That is about 0.4 s of serving per proof with
the check and 0.2 s without. Timers around the plugin's three steps, over 76
proofs, averaged 0.02 s to build a proof, 0.16 s to check it, and 0.18 s to
send it and wait for the verifier's answer.

## 0006-return-tile-hash.patch

Adds `tile_hash_v4` to the proof library's Python module. It runs every step
of upstream's verify function except the comparison with the target, and
returns the tile's hash, or nothing for a tile that upstream's acceptance
rule rejects. The verify function itself is unchanged. A verifier that checks
tiles picked from a commitment needs the hash, to compare with the one the
prover committed.

## 0007-compact-known-weights-transport.patch

Adds `MINER_COMPACT_KNOWN_WEIGHTS=true` to encode submissions with this
repository's compact transport. It requires `pouw` on the GPU sender's
`PYTHONPATH`; `run_e2e.sh` supplies that path. The default remains ordinary
proofs, and the upstream proof format, arithmetic, and verify function are
unchanged. Self-verification remains controlled by patch 0005.

`MINER_PROOF_METRICS_PATH` optionally records build, self-check, encoding, RPC,
and total submission durations, proof payload bytes, dimensions, and outcome
as JSON lines. `MINER_PROOF_METRICS_LIMIT` caps records per process and path
at 10000 by default. Metrics failures do not fail a proof submission. A
`sent` outcome means the RPC returned; verifier acceptance is read from the
verifier's own log.

## 0008-cpu-winner-handoff.patch

Adds an experimental dense-layer handoff with `PEARL_CPU_WINNER_HANDOFF=true`.
After the hit reader owns the CPU data and rearms its signal, GPU leases can
be released before activation commitment construction and submission waiting.
`PEARL_CPU_WINNER_QUEUE_LIMIT` bounds pending CPU entries (default eight).
The limit counts entries, not bytes; actual host memory depends on shapes.
The original completion token remains live until the CPU continuation ends.
Mixture-of-experts callbacks retain their original behavior.

`PEARL_COMPLETION_METRICS=true` records diagnostic stage timing, lease
occupancy, and queue information. Keep these high-frequency logs in separate
diagnostic runs so they do not confound primary throughput comparisons. The
handoff and diagnostics are off by default. CPU tests cover ownership,
admission, saturation, and completion. The serving measurements in
`docs/decisions/0012-serving-ab.md` found no consistent handoff benefit.

## 0009-keep-gil-atomic-poll.patch

Adds `PEARL_KEEP_GIL_ATOMIC_POLL=true` to keep Python's interpreter lock
while reading the hit signal's single atomic status word. The flag is read
at module import. The default keeps upstream's `ctypes.CDLL` binding; the
option uses `ctypes.PyDLL` for this load alone. Both call the same
`__atomic_load_4` function with acquire ordering. Payload copies, reset
kernels, and other foreign calls are unchanged.

Releasing the lock for one atomic load can delay the completion thread
while it waits to reacquire the lock. CPU tests check values, binding
selection, acquire ordering, and the no-hit path. The serving comparison in
`docs/decisions/0012-serving-ab.md` found no consistent polling benefit.

## 0010-strict-dense-coverage.patch

Adds `PEARL_STRICT_DENSE_COVERAGE=true` and
`PEARL_STRICT_DENSE_TIMEOUT_S` (default ten seconds). Strict dense serving
waits outside the launch-admission locks when bounded completion resources
are occupied, then refreshes its job before retrying. Unsupported or unavailable
paths fail explicitly instead of selecting ordinary multiplication. Small
batches use the configured padded buckets; include a 64-row bucket for them.
Explicit startup profiling and capture scopes may use the original path.
Linear records include the exact layer name for per-layer coverage audits.

This implements dense dispatch only. It does not add attention or prove that
an accepted workload is a complete inference. The normal default remains off.

## 0011-prove-output-head.patch

Adds `PEARL_PROVE_LM_HEAD=true` for an untied BF16 `lm_head.weight`. Its noisy
output feeds vLLM's logits processing and sampling, and its ordinary proofs
use the same verifier as transformer projections. Padded/added vocabulary,
tied weights, and incompatible source formats fail explicitly.
`PEARL_LM_HEAD_M_BUCKETS` defaults to `64,256,1024`; dispatch, compilation,
and memory reservation use those head-specific bounds. The former head was
BF16, so the new path requires numerical validation as well as GPU execution
tests. Default head execution remains unchanged.

## 0012-strict-log-flush.patch

Flushes step and linear records during strict serving without an extra
request. The benchmark can set `BENCH_FLUSH_LOGS=0`, avoiding the former
64-token request that would itself incur protected attention and padding.
Default buffered logging and explicitly scoped startup behavior remain unchanged.

## Archived patches

`patches/archive/` keeps a patch written for upstream's 7-bit plugin, at
commit `d7c517d267f10f5bcbbdc366f3e603942f9a5ab5`. `scripts/fetch_upstream.sh`
applies only the patches in `patches/`, and this one applies only to that
commit.

`0001-release-gil-in-proof-trees.patch` builds each proof's Merkle trees with
Python's global interpreter lock released, proposed upstream as
pearl-research-labs/pearl#473. The fp8 plugin builds its proof trees in other
code.
