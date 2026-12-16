# Next steps

Open work, most important first. When an item is done, delete it here and
record the result in the README or a decision record.

- [ ] **Make proofs cheaper for the GPU.** Each proof costs about 0.4 s of
  serving on an H100, so the default win probability keeps proofs rare, and a
  work estimate needs an hour to settle within about 3%. The plugin builds
  and checks each proof inside vLLM's engine process. With the 7-bit plugin,
  building proof trees outside Python's global interpreter lock cut the cost
  by a third.

- [ ] **Does the prover hold the whole declared model?** A proof binds one
  matrix, any declared matrix earns the same credit, and tensors the plugin
  doesn't prove never appear. Comparing each matrix's share of accepted
  proofs with its share of the model's multiply-adds is one starting idea;
  having each job's random value pick the matrices that count is another.
  Rerunning requests, as inference recomputation does, covers the tensors no
  proof names.

- [ ] **How much of a tile's work can be done before its job?** Both sides'
  noise bases come from the weights key, which lasts up to 20 minutes, so
  only the activation side's commitment and 32 noise coefficients per row
  wait for the job. That a tile still costs its full multiply-adds rests on
  upstream's acceptance rule for winning tiles, which pouw applies but
  hasn't examined.

- [ ] **Prove mixture-of-experts layers.** The fp8 plugin proves only the
  first grouped multiplication of such a layer, and its proofs carry a
  routing witness. The verifier rejects them. Supporting them means checking
  the witness, declaring the stacked expert matrix, and crediting each
  expert.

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

- [ ] **Keep the verifier up with the GPUs.** With 7-bit proofs the verifier
  hashed every declared matrix of a proof's shape for each new job, and on a
  pod its verdicts lagged proofs by up to 20 s, so honest proofs failed the
  on-time check. With fp8 proofs it hashes once per weights key, every five
  minutes, and on an H100's host the oldest honest proof arrived 6 s into
  its job. Upstream's verify takes about 0.2 s per proof with Python's lock
  held, so one verifier process checks about five proofs a second.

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
  Upstream's fp8 scheme adds noise of rank 32 before rounding to 8-bit
  floating point, with the noise bases fixed by the weights key.

- [ ] **Can a proof show that its inputs came from real requests?** A proof
  shows that a multiplication used the declared weights, not where its
  activations came from, and vLLM's warm-up on dummy inputs earns valid
  proofs too. Rerunning the requests behind a proof's rows, as inference
  recomputation does, is one starting idea.
