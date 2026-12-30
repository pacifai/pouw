# Next steps

Open work, most important first. When an item is done, delete it here and
record the result in the README, [docs/testing.md](docs/testing.md), or a
decision record.

## To finish v0.2.0

- [ ] **Run the protocol on a GPU, on the final code.**
  [docs/testing.md](docs/testing.md) lists what the session should cover. The
  committer has only met the CPU: what does copying a pass off the GPU cost,
  how old is the key when a commitment goes out, and does opening the picks
  keep up with a loaded server? On four cores without a GPU, opening the 4,414
  picks of a fully loaded H100's five seconds takes about 30 seconds, by
  arithmetic from single openings, most of it hashing the activations again.

- [ ] **Measure the noise's cost at the new pin.** The README's figures are of
  upstream's plugin of 2026-11-30. It has since moved its kernels into vLLM's
  graphs, as our patches did, so its own overhead has changed.

- [ ] **Find out whether every honest tile now recomputes.** The verifier allows
  for the one known way in which a GPU rounds otherwise than upstream's library
  ([record 0015](docs/decisions/0015-either-rounding.md)). If a GPU session
  shows another, `wrong_tile_voids = false` keeps it from voiding a commitment.

## Security

- [ ] **What credit should a verifier require of a GPU?** Credit is a floor on
  the work done with the declared weights. How much must an honest server show
  before what is left of the GPU is too little for other work, and which
  settings and loads reach that?

- [ ] **Does the prover hold the whole declared model?** Any declared matrix
  earns the same credit, and tensors that no claim names never appear.
  Comparing each matrix's share of the credit with its share of the model's
  work is one starting idea. Running requests again covers the rest.

- [ ] **How much of a tile's work can be done before its activations key?** The
  noise bases come from the weights key, which lasts up to 20 minutes. That a
  tile still costs its full multiply-adds rests on upstream's filter.
  Structured weights and inner dimensions above 1,024 are untested against it.

- [ ] **Does upstream's filter match its paper?** The paper lists four checks:
  entry liveness, a noise floor, tamed products, and a cap of 1/16 on
  unpredictable summands. The pinned code
  (`zk-pow/src/v4/api/jackpot_policy.rs`) drops tamed products, adds a noise
  coverage check for each row, and caps unpredictable summands at 1/20.

- [ ] **Does upstream's noise satisfy the paper's assumptions?** The paper
  assumes uniformly random noise of a fixed rank over a finite field. The fp8
  scheme adds noise of rank 32 before it quantizes again.

- [ ] **Can declared weights be cheap to compute?** Low-rank or sparse weights
  might let a prover compute tile hashes faster than an honest multiplication.
  A check when the weights are declared is one starting idea.

- [ ] **Can the credit show that the inputs came from real requests?** Made-up
  activations earn credit too. Running the requests behind a tile's rows again
  is one starting idea.

- [ ] **Can commitments chain one layer's output to the next layer's input?**
  Nothing ties a multiplication's inputs to the output of the one before.
  Committing to each output as well would let a verifier check that a picked
  tile's activations follow from the layer below, and would cover attention
  through the projection that feeds it.

- [ ] **Name the GPU.** In confidential computing mode, a GPU signs attestation
  reports, which state its identity and firmware, with a key that NVIDIA
  certifies. If a GPU got activations keys of its own, and only after such a
  report checks out, a host couldn't make up GPUs. The ID would be the identity
  key burned into the chip, which certifies the key that signs.

- [ ] **Can work be tied to the GPU that did it?** A signed ID isn't enough,
  since a neighboring GPU can do the work under it, and a report signs none of
  the GPU's multiplications. A trusted execution environment on the host, such
  as Intel TDX, could vouch for the software that hands work to each GPU.
  Telemetry could show a GPU that is idle while it earns credit, if the host
  couldn't alter it.

## Coverage and models

- [ ] **Cover tied and padded output layers.** `patches/0011` refuses an output
  layer that shares the embeddings' weights, as many small models' do, and one
  whose vocabulary vLLM pads to a multiple of 64. The verifier could declare
  the embeddings' matrix, and the checkpoint's with rows of zeros added.

- [ ] **Which other GPUs compute a tile as an H100 does?** The verifier accepts
  the H100's format alone. An H200 has the same architecture, and whether its
  tiles recompute is unchecked. A B200 has a format of its own.

- [ ] **Prove mixture-of-experts layers.** On a B200 or a B300, the fp8 plugin
  adds noise to the first of an expert layer's two multiplications in prefill,
  and in generation to rows of zeros that it appends to the batch. Its tiles
  carry a routing witness, and the verifier refuses them. Supporting them means
  writing the tiles' hashes in the kernel for those GPUs, proving the rows of
  real requests in generation too, putting which tokens went to which expert in
  the commitment, checking that the declared model's router chose them,
  declaring the stacked expert matrix, and crediting each expert's tiles.

- [ ] **Let anyone check a transcript without the weights or activations.** The
  verifier needs the declared weights, and an opening shows it four rows of
  activations in the clear, for 4,414 tiles in each commitment. Upstream has a
  zero-knowledge proof of the same check for one tile
  (`zk-pow/src/v4/api/zk.rs`), which pouw doesn't use. Supporting it means
  combining the proofs of a commitment's picked tiles, and keeping one fixed
  hash of the weights. That hash changes with every weights key today, so
  someone without the weights can't tell that it is still the declared model's.
  Is the check still sound if the weights key enters only the noise, and what
  do the proofs cost the prover and the verifier?

- [ ] **Run a model too large for one GPU.** Llama 3.1 8B split across two H100s
  worked. A model that needs the split, and a split across four or more GPUs,
  are untested.

## Cost

- [ ] **How often should a prover commit?** A commitment opens 4,414 tiles
  whatever its size, about 160 MB and 5.4 minutes of one verifier core for
  Llama 3.1 8B. By arithmetic, a commitment every ten seconds keeps 33 cores
  busy for each loaded H100, and one every five minutes keeps one busy. A
  longer interval dates the work less finely, and a prover holds about 12 GB
  of activations for each second of it. Can a GPU repeat a multiplication bit
  for bit, so that the prover recomputes picked tiles in place of holding them?

- [ ] **Lower the noise's cost at small batches.** Hashing and adding noise cost
  a fixed time for each multiplication, which a small batch spreads over less
  work (README). Which part of it can go?
