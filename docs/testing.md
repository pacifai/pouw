# What proves that it works

Each feature of the protocol, the tests behind it, what they ran on, and what
is still untested. CI builds upstream's library at the pinned commit with the
patches applied, and runs every test on each pull request. The tests use
upstream's real library and a CPU prover that computes real noisy tiles. The
weights are small and random, except where the table says otherwise.

| Protocol | What is tested | Test file | Ran on |
|---|---|---|---|
| SETUP: declared weights | Quantizing, hashing and opening as upstream does; vLLM's fused layers and tensor-parallel shards | `test_quantized_matrix`, `test_declared_weights` | CPU |
| SETUP, on a real model | Real Llama 3.1 8B matrices, one with a changed value | `test_real_weights` | CPU in CI; H100, 2026-12-03 |
| SETUP: settings | Every default, and refusal of wrong or unknown values | `test_settings` | CPU |
| ISSUE_KEYS | When keys change and expire; upstream's own client reads them; signatures | `test_beacon` | CPU; H100, 2026-12-03 |
| NOISY_MULTIPLY | The hash of each tile that the GPU computes is the one the verifier recomputes | None on a GPU. By hand | H100, 2026-12-21 and 2026-12-22: 34,573 picked tiles, all equal |
| COMMIT: claims and picks | Picks follow the key, the root and the claims, in proportion to the work | `test_commitment`, `test_merkle_tree` | CPU |
| OPEN | Weight rows left out and put back byte for byte | `test_quantized_matrix` | CPU |
| CHECK 1: fresh key | Late, early, unknown, forged | `test_check`, `test_transcript` | CPU |
| CHECK 2: declared weights | One changed code or scale, undeclared shape, expired or made-up weights key | `test_check` | CPU; H100, 2026-12-03, with one weight changed in each matrix |
| CHECK 3: new work | A repeat alone, beside new work, within one commitment, across transcripts | `test_check`, `test_transcript` | CPU |
| CHECK 4 to 6: picks, hashes, paths | Made-up and uncommitted hashes, tiles not picked or opened twice, another GPU's format, every leaf size of the activations, changed activations, false tiles that the picks miss | `test_check` | CPU |
| CHECK 7: filter | Easy tiles, rows with too little noise, padding, a batch of padding alone | `test_check` | CPU |
| Mixture-of-experts tiles | Honest credit, another expert's tile, another or a changed routing, a row listed twice, experts claimed as dense and the reverse, fp8 checkpoints read as the plugin reads them | `test_experts`, `test_commitment`, `test_declared_weights`, `test_plugin_patches` | CPU |
| The router's choice of experts | Rows sent to other experts, one row moved to another expert, honest rows whose products are nearly equal, coarse codes with a large scale, rows that aren't finite, a missing or wrong router | `test_router`, `test_experts`, `test_declared_weights` | CPU |
| CHECK 8: credit | The proven share when every pick is opened, nothing when one is missing, less for filtered tiles | `test_check`, `test_commitment` | CPU |
| Transcripts | Written by `prove` with a beacon, and checked without it by `check-transcripts` | `test_transcript`, `test_cli` | CPU |
| The live verifier | Openings checked at once, slow and vanishing clients, oversized requests | `test_cli`, `test_json_rpc`, `test_gil` | CPU |
| Coverage report | Work split by operation and reason, on made-up logs | `test_coverage` | CPU |
| The patched plugin | Its batch sizes, its step log, and what each layer keeps for a commitment, with stand-ins for the kernels | `test_plugin_patches` | CPU |

[patches/README.md](../patches/README.md) says the same for each patch to
upstream's plugin.

## Not tested

- **The code here against a GPU.** The H100 sessions ran earlier versions of
  the verifier, and upstream's plugin of 2026-11-30. The final code has only
  met the CPU prover, and the plugin at the pinned commit hasn't run with the
  patches on any GPU.
- **An expert's tile from a GPU.** Patch `0009` writes the hashes of such tiles
  on a B200, and hasn't run on one. Only the CPU prover has made them.
- **The kernel's part of patch `0009`, and the hook of `0004` into vLLM**, have
  no automated test. They need a GPU.
- **The GPU's commitments** came from a script that is not in this repository.

## The next GPU session

One session on the final code, on one H100 unless noted, should cover:

1. **The whole protocol at the default settings.** The GPU commits under each
   key and opens every pick. Every commitment is credited.
2. **Keys that change while vLLM replays its graphs.** Upstream writes the
   current keys to the GPU before each forward pass. Every tile recomputes
   under the key that its commitment names.
3. **Padding.** At a light load, the credit leaves the padding out and agrees
   with the coverage report.
4. **The strongest cheater.** A prover that serves and does other work on the
   same GPU, alternating between them and doing both at once, and shows as
   much credit as it can.
5. **Other weights.** A served model with one weight changed in each matrix is
   refused.
6. **Speed and coverage** by load, and the verifier's cost for each proven
   share, to replace the README's figures.
7. **Rows with one very large activation**, which language models are known to
   produce at their first token. How many of an honest server's tiles does the
   filter ignore, and does every other one recompute?
8. **Two GPUs** with `tensor_parallel = 2`, and an H200, if its tiles are to
   count.
