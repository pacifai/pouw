# Next steps

Open work, most important first. When an item is done, delete it here and
record the result in the README or a decision record.

- [ ] **Launch the noisy multiplication without Python's cost.** On an H100
  a layer's four multiplications take 3.7 times as long noisy as plain
  inside vLLM, and 1.24 times in GPU time alone (README). The difference is
  host time: four kernel launches from Python for each call, a copy of the
  input, and bookkeeping on a second thread. A trial patch that replays the
  launches from CUDA graphs brought a layer from 11.7 ms to 5.6 ms, of which
  the GPU needs 4.5 ms. What takes the last millisecond is unmeasured, the
  patch stalls when it records a graph under load, and the launch code is
  upstream's to change.

- [ ] **What credit should a verifier require of a GPU?** Credit is a floor
  on noisy work. On an H100 under MPS, made-up prompts showed all the credit
  they earn alone, 9 × 10¹³ multiply-adds a second, while a training job
  that fills the GPU kept 60% of its speed beside them (README). The noisy
  kernels' GPU time allows about 4 × 10¹⁴, so a required credit bounds what
  else a GPU did only once the plugin's launches let a server approach that
  (first item). Until then, which settings and which load make an honest
  server reach a given bar, and what does it cost them? One process doing
  both jobs is unmeasured.

- [ ] **Make proofs cheaper for the GPU.** Each proof costs about 0.4 s of
  serving on an H100, so the default win probability keeps proofs rare, and a
  work estimate needs an hour to settle within about 3%. Skipping the
  plugin's own check of each proof (`patches/0005`) halves that. For the
  0.2 s left, the plugin took 0.02 s to build a proof and 0.18 s to send it
  and wait for the verifier's answer, on a side thread. The verifier's use
  of the pod's CPU is not the cause: with the verifier and vLLM on separate
  cores a proof still cost 0.21 s. What holds vLLM up during that wait is
  unmeasured; Python's global interpreter lock while the proof is encoded is
  the candidate left.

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
  upstream's acceptance rule for winning tiles. A search over fifteen kinds
  of structured activations found none cheaper (README), at an inner
  dimension of 1,024 on the CPU. Structured weights, larger dimensions, and
  the B200's format, where the noise is half the signal, are untested.

- [ ] **Does upstream's acceptance rule match its paper?** The paper lists
  four checks: entry liveness, a noise floor, tamed products, and a cap of
  1/16 on unpredictable summands. The pinned code
  (`zk-pow/src/v4/api/jackpot_policy.rs`) drops tamed products, adds a
  per-row noise coverage check, and caps unpredictable summands at 1/20.
  The paper calls the implementation authoritative. Tamed products was its
  answer to activation rows aligned with weight rows; copies of weight rows
  cost the full multiplication in the search above, which is one test of
  the replacement and not an argument for it.

- [ ] **Let anyone check a transcript without the weights or activations.**
  The verifier needs the declared weights, and an opening shows it four rows
  of activations in the clear, for 4,414 tiles in each commitment. Upstream
  has a zero-knowledge proof of the same check for one tile
  (`zk-pow/src/v4/api/zk.rs`), which pouw doesn't use. Supporting it means
  combining the proofs of a commitment's picked tiles, and keeping one fixed
  hash of the weights. That hash changes with every weights key today, so
  someone without the weights can't tell that it is still the declared
  model's. Is the check still sound if the weights key enters only the
  noise, and what do the proofs cost the prover and the verifier?

- [ ] **Prove mixture-of-experts layers.** The fp8 plugin proves only the
  first grouped multiplication of such a layer, and its proofs carry a
  routing witness. The verifier rejects them. Supporting them means putting
  which tokens went to which expert in the commitment, checking that the
  declared model's router chose them, declaring the stacked expert matrix,
  and crediting each expert's tiles.

- [ ] **Commit to every tile on the GPU.** The verifier takes commitments to
  every tile's hash, a hash of each commitment picks the tiles to open, and
  the CPU prover commits (`committed_tiles`, ADR 0009). Upstream's kernels
  report only winning tiles. Can they write every tile's hash, or a Merkle
  root per launch, at serving speed? How much storage do the hashes and the
  activations behind them take until a commitment closes? Arithmetic says
  about 1.3 MB per token for Llama 3.1 8B.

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

- [ ] **Choose the plugin's settings for coverage.** Three settings raised
  the noisy share on an H100: 16 or 32 noisy calls waiting at once in place
  of 8, four batch sizes in place of two, and a minimum batch of 256 or 64
  tokens in place of 1,024. The README gives what each bought and cost. A
  limit of 64 reserved 42 GiB and vLLM could not start. Which of them should
  `scripts/run_e2e.sh` set, and should the verifier's operator require
  them? The prover chooses them today, and nothing tells the verifier which
  it chose.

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
  multiplication, so its batches fall below the 1,024 tokens the plugin
  needs. A minimum of 64 tokens covered 12% of a decode-heavy load, 19%
  slower. vLLM's default mode replays decode from CUDA graphs, which the
  plugin leaves plain: none of that load's decode was noisy, and it ran 2.5
  times as fast as without the graphs. Covering decode at vLLM's default
  speed needs the plugin's noisy path inside the graphs, which is upstream's
  to build.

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

- [ ] **Can commitments chain one layer's output to the next layer's input?**
  A proof binds a multiplication's inputs, and nothing ties them to the
  output of the multiplication before. Committing each output as well would
  let a verifier check that a picked tile's activations follow from the
  layer below, and would cover the attention products through the
  projection that feeds them. On an H100, a tile's output recomputed on the
  CPU matched the GPU's in 73,727 of 73,728 cells, and the steps between
  multiplications were bit-equal except the position rotation. Untested:
  the cost of hashing and storing every output, and a verifier for it.
- [ ] **Can a proof show that its inputs came from real requests?** A proof
  shows that a multiplication used the declared weights, not where its
  activations came from, and vLLM's warm-up on dummy inputs earns valid
  proofs too. Rerunning the requests behind a proof's rows, as inference
  recomputation does, is one starting idea.
