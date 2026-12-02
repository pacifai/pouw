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
fail. Patch 0001 is the `release-gil-in-proofs` branch of the `pacifai/pearl`
fork: regenerate it there with `git diff <pinned commit> HEAD`. To move the
pin, change `patches/UPSTREAM`, check that each patch still applies, and
rerun the tests.

## 0001-release-gil-in-proof-trees.patch

Lets the vLLM plugin build each proof's Merkle trees with Python's global
interpreter lock (GIL) released. The GIL is the lock a Python thread must
hold to run Python code. The patch is the four commits on
`release-gil-in-proofs` in the `pacifai/pearl` fork, proposed upstream:

- `MerkleTree::from_vec` builds a tree from an existing buffer.
- `MerkleTree.from_buffer(data, key)`, in the Python bindings, takes an int8
  buffer such as a NumPy array, copies it once into a zero-padded buffer with
  the GIL held, and builds the tree with the GIL released. Its root equals
  `MerkleTree(pad_to_chunk_boundary(bytes(data)), key)`.
- The plugin's `MatrixMerkleTree` passes the tensor's NumPy view to
  `from_buffer`.

The verifier and the CPU prover also build their trees with `from_buffer`.

Upstream builds each proof inside vLLM's engine process. Building a tree
copied the matrix four times (`tobytes()`, two copies in
`pad_to_chunk_boundary`, and the tree's own copy) and held the GIL through
the copies and the hash, so every win stalled inference. The copy keeps the
GIL so that no other Python thread can change the buffer mid-copy.

On one H100, with alternating builds, the same load ran in 21.5 s with the
patch and 32.4 s without it, against 12.3 s with proofs off. The patch's
tests are in the fork.

## 0002-send-gpu-id.patch

Lets the vLLM plugin send its GPU's UUID, the unique ID the driver assigns
each GPU, in `getMiningInfo`, so a verifier with `attribute_gpus = true` in its
settings file gives each GPU its own jobs. It is off by default; set
`MINER_SEND_GPU_ID=true` to enable it. The ID is self-reported, so the patch
is a proof of concept for per-GPU jobs; see ADR 0005. The patch changes three
files in `miner/miner-base` and is independent of 0001.

The plugin reads the current CUDA device's UUID on its first GEMM (a general
matrix multiplication), on the thread that runs it, and sends it from the
next job update, within about a second. Proofs before then use the shared
job and carry no GPU ID. With several GPUs, each worker process reports its
own.

Several GPUs work only when each serves a whole copy of the model. With
tensor parallelism, each GPU holds a slice of each matrix, so its proofs'
Merkle roots match no declared matrix, and honest proofs fail the
declared-weights check.

The UUID is whatever the driver reports, and nothing signs it, so a dishonest
host can fake it. Upstream's own gateway rejects the extra parameter, so use
this setting only with this repository's verifier.

## 0003-log-gemm-shapes.patch

Lets the vLLM plugin's `should_use_noisy_gemm` log each decision. When
`MINER_LOG_GEMM_SHAPES` names a file, the plugin appends one JSON line per
int7 GEMM, a multiplication of 7-bit integers: the time, `m`, `n`, `k`, and
whether the noisy multiply ran. It buffers lines and writes them 4,096 at a
time. Without the variable, it does nothing.

Proofs cover only the batches that used the noisy multiply. The share of
int7 GEMM work that earned proofs also needs the batches under `min_m` that
used the plain multiply. The session file reads the log for each run's noisy
share and proven share, and `runpod/record.py --shapes` turns it on. Leave it off for timing
runs, since it adds a Python call and file writes per GEMM.

## 0004-log-forward-steps.patch

Lets the vLLM plugin log every forward pass. When `MINER_LOG_STEPS` names a
file, the plugin wraps vLLM's GPU model runner and appends one JSON line per
forward pass: the time, the tokens and padded tokens, the requests, the
query-key pairs that attention computes, and the CUDA graph mode (`NONE`,
`PIECEWISE`, or `FULL`). A CUDA graph is a recorded sequence of GPU kernels
that vLLM replays without running Python. The line comes from vLLM's
scheduler output, so it covers passes replayed from a graph, which
`patches/0003` misses. Without the variable, it does nothing.

`python -m pouw coverage` reads this log with 0003's to count every
multiply-add by operation and by what kept it from earning proofs. The patch
adds `vllm_miner/step_log.py` and three lines to `register.py`, and depends on
vLLM's internal `GPUModelRunner` methods.
