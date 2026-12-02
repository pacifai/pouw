# Next steps

Open work, most important first. When an item is done, delete it here and
record the result in the README or a decision record.

- [ ] **Move to upstream's 8-bit floating-point scheme.** Upstream's fp8
  plugin, pearl-research-labs/pearl#311, serves any bf16 checkpoint and
  proves every dense layer whose shape it supports, including the layers the
  7-bit checkpoint keeps in fp8, such as `down_proj`. It replaces the 7-bit
  path, so most of `src/pouw/upstream/` changes: proofs open 8-bit codes and
  a bf16 scale per 8 values, each job carries a short chain of headers,
  ranks are fixed at 32, and each job sets its own tile size. The verifier
  has to convert the declared bf16 weights as the plugin does, credit each
  proof with its own tile's multiply-adds, and pin each GPU's device type,
  since the device the proof names sets the acceptance rules. The plugin
  drops some winning tiles under an extra acceptance rule, so the work
  estimate undercounts by a factor to measure.

- [ ] **Commit to every tile, and let the verifier pick.** Today a tile gets a
  proof when its own hash falls below the target, so inputs crafted to make
  tiles win more often would earn more credit than their work. In the
  protocol's other mode, the prover stores every tile's hash and the inputs
  behind them, sends one Merkle root of the hashes per job, and proves the
  tiles the verifier picks with its own random bits afterward. That needs a
  Merkle tree over every tile's hash at serving speed, on the GPU, and storage
  for each job's inputs until the verifier picks. How much storage, and for
  how long, is unmeasured.

- [ ] **Measure coverage on real loads.** The share of a model's work that
  earns proofs depends on the load. On one H100 serving the 7-bit Llama 3.1
  8B on 2026-12-02, 63% of all multiply-adds ran the noisy multiplication
  with long prompts, 46% with mixed lengths, and under 1% with short prompts
  and long answers. The tooling that counts every multiplication by kind,
  format, and batch size is on the `coverage-measurement` branch. Land it,
  rerun it after the fp8 move, and compare the credited work with the GPU's
  peak rate.

- [ ] **Prove decode steps.** Decode adds one row per running request to each
  multiplication, so its batches fall below the 1,024 tokens the plugin needs,
  and vLLM replays most of them from CUDA graphs, which skip the noisy path.
  Both have to change to prove decode, which was 61% of the work in the
  decode-heavy coverage run.

- [ ] **Accept proofs from matrices split across GPUs.** With tensor
  parallelism, each GPU's proofs commit to its own slice of a weight matrix,
  and the verifier holds only whole matrices, so honest proofs fail the
  declared-weights check. The verifier has to split the declared weights the
  way the engine does and keep a root for each slice. The fp8 plugin already
  commits per slice under tensor, data, and expert parallelism.

- [ ] **Keep the verifier up with the GPUs.** The verifier hashes every
  declared matrix of a proof's shape again for each new job, 3.76 GB for a
  `gate_up_proj` proof, and on a pod its verdicts lagged proofs by up to
  20 s, so honest proofs failed the on-time check. Each added GPU adds jobs.
  Comparing the opened columns with each candidate and hashing only the match
  cuts the hashing by 4.5 to 11 times on the recorded runs. In the fp8 scheme,
  the weights' key changes only every few jobs.

- [ ] **Make proofs cheaper for the GPU.** `patches/0001`, proposed upstream
  as pearl-research-labs/pearl#473, builds proof trees with Python's global
  interpreter lock released, which cut inference with proofs from 3.5 to 2.3
  times plain inference. The noisy multiplication alone costs 1.3 times. The
  rest comes from building each proof inside vLLM's engine process. The fp8
  plugin builds proofs differently, so measure it again after the move before
  choosing a fix.

- [ ] **Sign the GPU's ID.** The GPU reports its own ID, so per-GPU
  attribution holds only against an honest host. In confidential computing
  mode, each GPU's attestation report could supply the ID. Open: which
  providers offer H100s in that mode.

- [ ] **Can declared weights be cheap to compute?** Low-rank or sparse
  weights might let a prover compute tile hashes faster than an honest
  multiplication, and earn more credit than its work. A check when the
  weights are declared is one starting idea.

- [ ] **Does upstream's noise satisfy the paper's assumptions?** The paper
  assumes uniformly random noise of a fixed rank over a finite field.
  Upstream's 7-bit noise has one factor with a single +1 and −1 per column,
  another with small integers, and uses plain integer arithmetic, and the fp8
  scheme adds noise before rounding.

- [ ] **Can a proof show that its inputs came from real requests?** A proof
  shows that a multiplication used the declared weights, not where its
  activations came from, and vLLM's warm-up on dummy inputs earns valid
  proofs too. Rerunning the requests behind a proof's rows, as inference
  recomputation does, is one starting idea.
