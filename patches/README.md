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

Several GPUs work only when each serves a whole copy of the model. With
tensor parallelism, each GPU holds a slice of each matrix, so its proofs'
Merkle roots match no declared matrix, and honest proofs fail the
declared-weights check.

The UUID is whatever the driver reports, and nothing signs it, so a dishonest
host can fake it. Upstream's own gateway rejects the extra parameter, so use
this setting only with this repository's verifier.

## Archived patches

`patches/archive/` keeps the patches written for upstream's 7-bit plugin, at
commit `d7c517d267f10f5bcbbdc366f3e603942f9a5ab5`. `scripts/fetch_upstream.sh`
applies only the patches in `patches/`, and these apply only to that commit.

- `0001-release-gil-in-proof-trees.patch` builds each proof's Merkle trees
  with Python's global interpreter lock released, proposed upstream as
  pearl-research-labs/pearl#473. The fp8 plugin builds its proof trees in
  other code.
- `0003-log-gemm-shapes.patch` logs the shape of every 7-bit multiplication
  and whether the noisy multiply ran.
- `0004-log-forward-steps.patch` logs every forward pass, with its tokens and
  its CUDA graph mode.
