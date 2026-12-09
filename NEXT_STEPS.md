# Next steps

Open work, most important first. When an item is done, delete it here and
record the result in the README or a decision record.

- [ ] **Make proofs cheaper for the GPU.** Each proof costs about 0.4 s of
  serving on an H100, so the default win probability keeps proofs rare, and a
  work estimate needs an hour to settle within about 3%. Skipping the
  plugin's own check of each proof (`patches/0005`) halves that. For the
  0.2 s left, the plugin took 0.02 s to build a proof and 0.18 s to send it
  and wait for the verifier's answer, on a side thread, with the verifier on
  the same pod. What slows serving during that wait is unmeasured: the
  candidates are Python's global interpreter lock while the proof is encoded,
  and the verifier's use of the pod's CPU. With the 7-bit plugin, building
  proof trees outside the lock cut the cost by a third.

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

- [ ] **Commit to every tile on the GPU.** The verifier takes commitments to
  every tile's hash, a hash of each commitment picks the tiles to open, and
  the CPU prover commits (`committed_tiles`, ADR 0009). Upstream's kernels
  report only winning tiles. Can they write every tile's hash, or a Merkle
  root per launch, at serving speed? How much storage do the hashes and the
  activations behind them take until a commitment closes? Arithmetic says
  about 1.3 MB per token for Llama 3.1 8B.

- [ ] **Check proofs on every core.** Upstream's verify function, and the
  tile-hash function beside it, hold Python's global interpreter lock: 32
  tiles took 1.4 s on one thread and on eight. A patch that releases the
  lock around both would let the verifier's threads run in parallel. The
  weight rows' noise depends only on the weights key and the matrix, and
  upstream recomputes it for every proof; how much of the 0.04 s to 0.15 s
  a tile it takes is unmeasured.

- [ ] **How long should a job last for committed tiles?** A commitment
  opens 4,414 tiles whatever its size, about 160 MB and 5.4 minutes of one
  verifier core for Llama 3.1 8B, so a longer job costs the verifier less
  for each tile: one core for each loaded H100 at five minutes, 33 at ten
  seconds, by arithmetic (ADR 0009). The default job lasts 15 s. A longer
  job dates the work less finely, since a prover can do a job's work at any
  time within it. It also outgrows the caps on what a job may commit, about
  25 s of multiplications at 3 prompts a second, and what a prover can
  hold: 12 GB of activations for each second of a loaded H100. Can a GPU
  repeat a multiplication bit for bit, so that a prover recomputes picked
  tiles in place of holding them?

- [ ] **Let more noisy calls wait at once.** The plugin starts a noisy call
  only while fewer than eight earlier ones wait for their results, which
  turned away 41% of the work at 3 prompts a second and 74% with 400 prompts
  sent at once. The plugin reserves GPU memory for the waiting calls, and at
  a limit of 256 it reserved 163 GiB and vLLM could not start. A limit
  between the two, such as 32, is unmeasured, and so is its cost in serving
  speed.

- [ ] **Count padding apart from useful work.** The plugin pads each noisy
  batch to 2,048 or 8,192 rows and proves the padding, which doubled the
  proven work at 3 prompts a second. A prover could earn credit on padding
  alone. Crediting only rows that tokens asked for needs the proof, or the
  plugin, to say how many rows were real. Four batch sizes in place of two
  halved the padding; the effect on serving speed is unmeasured.

- [ ] **Explain the gap between proven and noisy work.** Across four loads,
  accepted proofs added up to between 75% and 93% of the noisy work with its
  padding. Winning tiles that arrived after their job expired account for a
  few percent, and each run's statistical spread is 7% to 21%. The rest is
  unexplained.

- [ ] **Measure coverage on real loads.** With recorded chat conversations,
  13% of the linear layers' work ran the noisy multiplication and 62% sat in
  batches under the plugin's 1,024-token minimum. The credited work hasn't
  been compared with the H100's peak, about 280 trillion multiply-adds a
  second of noisy multiplication.

- [ ] **Prove decode steps.** Decode adds one row per running request to each
  multiplication, so its batches fall below the 1,024 tokens the plugin needs,
  and vLLM replays most of them from CUDA graphs, which skip the noisy path.
  Both have to change to prove decode, which was 61% of the work in the
  decode-heavy coverage run.

- [ ] **Run a model too large for one GPU.** The verifier declares each
  tensor-parallel shard of a matrix, and Llama 3.1 8B split across two H100s
  earned proofs. A model that needs the split, such as Llama 3.1 70B, hasn't
  run, and neither has a split across four or more GPUs.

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
