# What proves that it works

Each feature of the protocol, the tests behind it, what they ran on, and what
is still untested. CI builds upstream's library at the pinned commit with the
patches applied, and runs every test on each pull request. The tests use
upstream's real library and a CPU prover that computes real noisy tiles. The
weights are small and random, except where the table says otherwise.

| Protocol | What is tested | Test file | Ran on |
|---|---|---|---|
| SETUP: declared weights | Quantizing, hashing and opening as upstream does; vLLM's fused layers and tensor-parallel shards | `test_quantized_matrix`, `test_declared_weights` | CPU |
| SETUP, on a real model | Real Llama 3.1 8B matrices of the transformer layers, one with a changed value | `test_real_weights` | CPU in CI; H100, 2026-12-03 |
| SETUP: settings | Every default, and refusal of wrong or unknown values | `test_settings` | CPU |
| ISSUE_KEYS | When keys change and expire; upstream's own client reads them; signatures | `test_beacon` | CPU; H100, 2026-12-03 |
| NOISY_MULTIPLY | The hash of each tile that the GPU computes is the one the verifier recomputes | None on a GPU. By hand | H100, 2026-12-21 and 2026-12-22: 34,573 picked tiles, all equal |
| COMMIT: claims and picks | Picks follow the key, the root and the claims, in proportion to the work | `test_commitment`, `test_tile_hashes` | CPU |
| OPEN | Weight rows left out and put back byte for byte | `test_quantized_matrix` | CPU |
| CHECK 1: fresh key | Late, early, unknown, forged | `test_check`, `test_transcript` | CPU |
| CHECK 2: declared weights | One changed code or scale, undeclared shape, expired or made-up weights key | `test_check` | CPU; H100, 2026-12-03, with one weight changed in each matrix |
| CHECK 3: new work | A repeat alone, beside new work, within one commitment, across transcripts | `test_check`, `test_transcript` | CPU |
| CHECK 4 to 6: picks, hashes, paths | Made-up and uncommitted hashes, tiles not picked or opened twice, another GPU's format, every leaf size of the activations, changed activations, false tiles that the picks miss, a row that the GPU rounds otherwise, wrong tiles that void nothing if set so | `test_check` | CPU |
| CHECK 7: filter | Easy tiles, rows with too little noise, padding, a batch of padding alone | `test_check` | CPU |
| Very uneven rows of activations | The kernel's rule for a row's smallest codes, its instructions carried out one by one | `test_uneven_rows` | CPU |
| The output layer | A tile of a matrix of Llama 3.1 8B's size, 128,256 by 4,096, and a batch of one request | `test_check` | CPU |
| CHECK 8: credit | The proven share when every pick is opened, nothing when one is missing, less for filtered tiles | `test_check`, `test_commitment` | CPU |
| Transcripts | Written by `prove` with a beacon, and checked without it by `check-transcripts` | `test_transcript`, `test_cli` | CPU |
| The live verifier | Openings checked at once, slow and vanishing clients, oversized requests | `test_cli`, `test_json_rpc`, `test_gil` | CPU |
| Coverage report | Work split by operation and reason, the output layer's by request, on made-up logs | `test_coverage` | CPU |
| The GPU's committer | Passes copied out of a layer's buffers become a transcript that earns credit; repeats, unknown matrices and keys, and passes without room are left out; each key is committed on time and once, on a clock that the test moves; openings that take long keep no room from new passes | `test_committer` | CPU, with ordinary memory for the GPU's |
| The B200's kernel | The changed function writes each tile's hash once and in its place, and every batch size of Llama 3.1 8B has a tuning that a B300 can run | `test_b200_kernel` | CPU, with stand-ins for the kernel's compiler |
| The B200's tiles | A verifier set to a B200 credits them and refuses an H100's | `test_check` | CPU |
| The patched plugin | Its batch sizes, its step log, what each layer keeps for a commitment and hands over after each pass, zeros in the rows that vLLM adds, and the output layer's graphs and refusals, with stand-ins for the kernels, the graphs and vLLM | `test_plugin_patches` | CPU |

[patches/README.md](../patches/README.md) says the same for each patch to
upstream's plugin.

## Not tested

- **The code here against a GPU.** The H100 sessions ran earlier versions of
  the verifier, and upstream's plugin of 2026-11-30. The final code has only
  met the CPU prover, and the plugin at the pinned commit hasn't run with the
  patches on any GPU.
- **The kernel's part of patch `0009`, and the hooks of `0004`, `0011`, `0012`
  and `0013` into vLLM**, have no automated test. They need a GPU.
- **A B200 or a B300.** Patch `0015` has run on neither, so no tile that such a
  GPU hashed has met the verifier.
- **The output layer on a GPU at this pin**: that its graphs record and replay,
  its hashes recompute, and how far sampling from its 8-bit product changes
  the tokens.
- **The committer beside a GPU**: how long the copies hold up the next pass,
  and whether it commits and opens in time under load. The commitments of the
  H100 sessions came from a script that is not in this repository.

## The next GPU session

`scripts/gpu_test.py` is a first, short session on one H100: whether the tiles
that the GPU hashed recompute, the output layer's included, under each leaf
size and while the keys change; what padding holds; rows with one very large
activation; and how far the next tokens move. `tests/test_gpu_script.py` tests
its checks on a CPU.

`scripts/layer_gpu_test.py` is shorter, and needs no model and no vLLM server: the
hashes of Llama 3.1 8B's matrix sizes at every batch size, on an H100, a B200
or a B300. `tests/test_layer_gpu_script.py` tests its check on a CPU. It hasn't
run on a GPU either.

The full session on the final code, on one H100 unless noted, should cover:

1. **The whole protocol at the default settings.** `scripts/serve.sh` commits
   under each key and opens every pick. Every commitment is credited, none is
   later than 15 seconds, and `commitments.jsonl` shows no launch left out.
2. **Keys that change while vLLM replays its graphs.** Upstream writes the
   current keys to the GPU before each forward pass. Every tile recomputes
   under the key that its commitment names.
3. **Padding.** At a light load, every row that vLLM or the plugin adds holds
   zeros, the credit leaves them out and agrees with the coverage report, and
   the next tokens are those of a server without `patches/0012`.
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
   Does any tile differ by more than the rounding that
   [record 0015](decisions/0015-either-rounding.md) allows for?
8. **The output layer.** Every batch size runs noisy, its tiles recompute, and
   the next tokens are compared with the bf16 layer's and with the plugin's
   8-bit weights without noise.
9. **Two GPUs** with `tensor_parallel = 2`, and an H200, if its tiles are to
   count.
