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

## 0007-release-gil-in-verify.patch

Releases Python's global interpreter lock while upstream's verify function,
and the tile-hash function of 0006, recompute a tile. Both take the header
and the proof as copies that the library owns, so nothing a Python thread
does in the meantime can reach them; the lock is taken back before the
result is returned. The verifier serves each connection on its own thread,
and with the lock held those threads ran one check at a time. The patch
builds on 0006, which adds the tile-hash function.

On a ten-core laptop, 32 checks of a 4,096-wide tile took 1.4 s on one thread
and on eight without the patch. With it they took 0.71 s on two threads,
0.36 s on four, and 0.25 s on eight.

## 0008-replay-noisy-stages.patch

Lets the vLLM plugin replay a noisy multiplication from a CUDA graph. It is
off by default; set `MINER_GRAPH_REPLAY=1` to enable it. A noisy
multiplication is four GPU kernels: encode the activations, hash them, add
the noise, and multiply. Upstream launches the four from Python on every
call. With the setting, the plugin's warm-up records them once per layer and
batch size, over buffers that every layer with the same weight shape shares,
and a serving call replays its recording with one call. A layer whose
recording fails launches its kernels as upstream does.

Upstream reserves GPU memory for one set of buffers per noisy call that can
be in flight. Replayed calls share their buffers, so with the setting the
plugin reserves one set per weight shape and batch size, when that is fewer.

When `MINER_GRAPH_STATS` names a file, the plugin keeps a JSON count of the
recorded graphs and of the replayed and launched calls in it.

On one H100 on 2026-12-21, outside vLLM, the four weight multiplications of
one Llama 3.1 8B layer took 5.35 ms launched from Python at 8,192 rows and
4.17 ms replayed, and 3.01 ms against 1.29 ms at 2,048 rows. A replay gave
the same output, bit for bit, as the launch.

## 0009-write-tile-hashes.patch

Lets the multiply kernel write the hash of every tile of its output. It is
off by default; set `MINER_WRITE_TILE_HASHES=1` to enable it. Upstream's
kernel hashes each 4 x 64 tile, compares the hash with the lottery target,
and publishes one winner. With the setting, the kernel stores each tile's
32-byte hash, row by row, in a buffer the caller passes as `digests`, and
publishes no winner, so the plugin sends no lottery proofs. A prover that
commits to its tiles needs every hash. The multiplication's result is
unchanged. The patch builds on 0008, whose buffers hold the hashes.

The patch changes the kernel for Hopper GPUs only, and nothing in this
repository reads the buffer yet.

On one H100 on 2026-12-21, the four multiplications of one layer took
4.16 ms with the hashes written and 4.17 ms with upstream's kernel at 8,192
rows. Under four loads, the verifier recomputed 30,864 tiles picked from
commitments over the written hashes, and every hash matched.

## 0010-run-noise-in-vllm-graphs.patch

Lets the noisy multiplications run inside vLLM's own CUDA graphs. It is off
by default; set `MINER_NOISE_IN_VLLM_GRAPHS=1` to enable it, and start vLLM
without `--enforce-eager`. Upstream serves every multiplication plain while
vLLM records a graph, so a step that vLLM replays is never noisy, and the
plugin asks for eager mode. With the setting, vLLM's recording waits for the
first job, and a multiplication it meets records its four kernels into
vLLM's graph, over buffers of its own layer and batch size. A replay runs
them with the job's keys as the GPU buffers hold them. The patch builds on
0008.

The counts file of 0008 gains the multiplications recorded noisy and plain.
The log of 0003 doesn't see replayed calls.

On one H100 on 2026-12-22, with 0009's hashes written, the verifier
recomputed 3,709 picked tiles from multiplications that vLLM's graphs
replayed, and every hash matched.

## Archived patches

`patches/archive/` keeps a patch written for upstream's 7-bit plugin, at
commit `d7c517d267f10f5bcbbdc366f3e603942f9a5ab5`. `scripts/fetch_upstream.sh`
applies only the patches in `patches/`, and this one applies only to that
commit.

`0001-release-gil-in-proof-trees.patch` builds each proof's Merkle trees with
Python's global interpreter lock released, proposed upstream as
pearl-research-labs/pearl#473. The fp8 plugin builds its proof trees in other
code.
