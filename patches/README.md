# Patches to upstream

Each patch is a `git diff` against the upstream commit in `patches/UPSTREAM`,
the head of upstream's open pull request for its 8-bit floating-point (fp8)
plugin, pearl-research-labs/pearl#311. `scripts/fetch_upstream.sh` checks out
that commit and applies every patch in name order, for a GPU host and for the
test image, so CI fails if one doesn't apply.

| Patch | What it adds | Protocol | Turned on by | Proof that it works |
|---|---|---|---|---|
| `0003-log-linear-calls` | One log line for each call to a linear layer: its shape, and that it ran noisy or why not | Coverage | `MINER_LOG_GEMM_SHAPES=<file>` | No automated test of the patch. `tests/test_coverage.py` tests the reader on made-up logs. Used in the H100 sessions |
| `0004-log-forward-steps` | One log line for each forward pass, also those replayed from a CUDA graph | Coverage | `MINER_LOG_STEPS=<file>` | As `0003` |
| `0006-return-tile-hash` | A function of the proof library that recomputes a tile and returns its hash, or nothing for a tile that the filter ignores. Other Python threads run meanwhile | CHECK, lines 5 and 7 | Always on | CI builds it, and every opening in the tests goes through it. `tests/test_gil.py` tests the threads |
| `0008-replay-noisy-stages` | The four kernels of a noisy multiplication recorded once and replayed with one call, in place of four launches from Python | NOISY_MULTIPLY | `MINER_GRAPH_REPLAY=1` | H100, 2026-12-21: a replay's output equals a launch's bit for bit. No automated test |
| `0009-write-tile-hashes` | The multiply kernel writes the hash of every tile, in place of reporting one winning tile | NOISY_MULTIPLY and COMMIT | `MINER_WRITE_TILE_HASHES=1` | H100, 2026-12-21: 30,864 picked tiles recomputed to the hash it wrote. No automated test |
| `0010-run-noise-in-vllm-graphs` | Noisy multiplications inside the CUDA graphs that vLLM replays by default | NOISY_MULTIPLY | `MINER_NOISE_IN_VLLM_GRAPHS=1`, without `--enforce-eager` | H100, 2026-12-22: 3,709 picked tiles recomputed to the hash it wrote. No automated test |

`0009` builds on `0008`, and `0010` on `0003` and `0008`. A patch without an
automated test needs a GPU, so run it there again after any change to it or to
the pin.

## Notes

**Logs.** `0003` gives these reasons for a multiplication that ran plain:

| Outcome | Reason |
|---|---|
| `small_batch`, `large_batch` | Fewer rows than `PEARL_MIN_MINING_TOKENS`, or more than the largest of `PEARL_M_BUCKETS` |
| `completions_in_flight`, `winner_checks_in_flight` | Too many earlier calls are unfinished |
| `job_changed` | The keys changed since the layer prepared for them |
| `kernel_not_ready`, `no_job`, `device_cooldown`, `out_of_memory`, `launch_failed`, `launches_suspended`, `graph_setup`, `graph_capture`, `layer_not_mineable`, `mining_off` | Start-up, shutdown, and failure states |
| `launch_declined` | None of the above was recorded |

Calls that a CUDA graph replays run no Python, so `0003` misses them and
`0004` still counts their forward pass. Leave both off for timing runs.
`0004` wraps internals of vLLM 0.28's model runner, so a vLLM upgrade can
break it.

**Hopper only.** `0009` changes the kernel for Hopper GPUs, such as the H100.

**Too little noise.** One activation that holds about four fifths of a row at an
inner dimension of 14,336 leaves the row with less noise than the filter's
floor. The GPU hashes such a tile, and upstream's quantization raises an error
before the filter runs. `0006` returns no hash for it, as for every tile that
the filter ignores, so one such row doesn't void an honest commitment.

**Keys in replayed graphs.** With `0010`, a replayed graph reads the
activations key from the GPU's memory, and only upstream's Python code writes
it there. A server whose multiplications all come from graphs could keep
computing under an old key. Whoever commits has to update every layer's key
when the beacon issues a new one. This comes from reading the code. The H100
session didn't test it.

**Speed.** On one H100 on 2026-12-21, outside vLLM, the four multiplications
of one Llama 3.1 8B layer took 5.35 ms launched from Python and 4.17 ms
replayed at 8,192 rows, and 3.01 ms and 1.29 ms at 2,048 rows. Writing the
hashes took no longer: 4.16 ms at 8,192 rows.

## Changing a patch

Check out the pinned commit, apply the patches, and edit the code. Then save
only the files that the patch changes, with
`git diff -- <its paths> > patches/<name>.patch`. To move the pin, change
`patches/UPSTREAM`, check that every patch applies, and rerun the tests and a
GPU session.

## Archive

`patches/archive/` keeps patches that v0.2.0 doesn't use. Nothing applies
them.

| Patch | What it did | Applies to |
|---|---|---|
| `0001-release-gil-in-proof-trees` | Built the lottery's proofs with other threads running. Proposed as pearl-research-labs/pearl#473 | Upstream's 7-bit plugin, at `d7c517d267f10f5bcbbdc366f3e603942f9a5ab5` |
| `0002-send-gpu-id` | Sent the GPU's self-reported ID | The pin |
| `0003-log-gemm-shapes` | The 7-bit form of `0003-log-linear-calls` | As `0001` |
| `0005-skip-proof-self-check` | Sent the lottery's proofs without checking them first | The pin, after `0002` |
