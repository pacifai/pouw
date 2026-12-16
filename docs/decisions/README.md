# Architecture decision records

Each architecture decision record (ADR) explains one design decision: the
problem, the choice, and its cost. Read the relevant record before changing a
check, the job format, or a claim about what the proofs show.

A record is kept as evidence. When a decision changes, a new record replaces
it, and the old one says so at the top.

| # | Decision | Why it matters |
|---|---|---|
| [0001](0001-replace-the-gateway.md) | Verifier in place of upstream's gateway | The proofs are upstream's own, checked by upstream's own verify function |
| [0002](0002-fresh-jobs-with-a-maximum-age.md) | Fresh jobs with a 15-second maximum age | It bounds when the work behind a proof happened |
| [0003](0003-check-every-weight.md) | Merkle root check on every declared weight matrix | It shows the GPU used the declared weights, every byte of them |
| [0004](0004-estimate-work-from-wins.md) | Work estimate from accepted proofs (superseded) | It turns proofs into an amount of work that can be compared with a GPU's capacity |
| [0005](0005-gpu-id-in-the-job.md) | Self-reported GPU ID in each job | It credits work to one GPU, with a known gap until the ID is signed |
| [0010](0010-picks-per-commitment.md) | The number of picks as the committed-tiles setting | It fixes what both sides compute and what a commitment costs, and leaves the share it protects to an assumption that can change |
| [0009](0009-committed-tiles.md) | Committed tiles, picked by the commitment's hash | It bounds the false work a prover can claim with no round trip, at the cost of more opened tiles |
| [0008](0008-tensor-parallel-shards.md) | A declared shard for each tensor-parallel GPU | It lets a model larger than one GPU earn proofs |
| [0007](0007-fp8-proofs.md) | fp8 proofs in one fixed format | It sets which proofs count, which weights they bind, and the work each stands for |
| [0006](0006-verifier-made-weights-keys.md) | Verifier-made headers that key the weight side | It lets upstream's fp8 proofs verify without a blockchain, and sets how long prepared weights last |
| [0011](0011-known-weights-transport.md) | Compact transport for declared weights | The verifier can restore the weight bytes from the checkpoint |
| [0012](0012-serving-ab.md) | Serving measurements | Compare proof transport and completion scheduling on the same GPU |
| [0013](0013-full-matrix-coverage.md) | Strict coverage checks | Detect missing matrix operations in serving benchmarks |
| [0014](0014-causal-qk.md) | Causal packed query–key commitments | Derive eligible tiles and exclude all skipped work from sampling and credit |
| [0015](0015-qk-compute-budget.md) | Bounded compute credit for packed QK | Cap work on prover-chosen operands separately from work on declared weights |
