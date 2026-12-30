# Decision records

Each record explains one design decision: the problem, the choice, what tests
it, and what it costs. Read the record before changing a check, a message, or
a claim about what the credit shows. When a decision changes, a new record
replaces it and the old one says so.

| # | Decision | Protocol |
|---|---|---|
| [0001](0001-replace-the-gateway.md) | Upstream's own library recomputes tiles, and pouw takes the place of upstream's gateway | CHECK, line 5 |
| [0002](0002-fresh-keys-with-a-maximum-age.md) | A new activations key every 5 seconds, and a commitment at most 15 seconds after it | ISSUE_KEYS, CHECK line 1 |
| [0003](0003-check-every-weight.md) | The Merkle roots of every declared weight matrix are checked | SETUP, CHECK line 2 |
| [0004](0004-estimate-work-from-wins.md) | Work estimated from winning tiles. Superseded by 0009 | |
| [0005](0005-gpu-id-in-the-job.md) | Self-reported GPU IDs. Withdrawn | |
| [0006](0006-verifier-made-weights-keys.md) | Weights keys that outlast activations keys | ISSUE_KEYS |
| [0007](0007-one-tile-format.md) | One tile format, and weights quantized as the GPU holds them | SETUP, CHECK line 5 |
| [0008](0008-tensor-parallel-shards.md) | A declared shard for each tensor-parallel GPU | SETUP |
| [0009](0009-commit-then-open.md) | A hash of the commitment picks the tiles to open | COMMIT, OPEN, CHECK lines 3 to 6 |
| [0010](0010-proven-share.md) | One setting for security against cost, the proven share | SETUP, CHECK line 8 |
| [0011](0011-transcripts.md) | Transcripts checked later, with the beacon's signatures | Non-interactive verification |
| [0012](0012-filtered-tiles-lower-the-credit.md) | Filtered tiles lower a commitment's credit | CHECK, lines 7 and 8 |
| [0013](0013-cover-the-output-layer.md) | Noise on the output layer, in graphs of its own | NOISY_MULTIPLY, SETUP |
| [0015](0015-either-rounding.md) | A tile is right with either rounding of a row's norm | CHECK, lines 5 and 6 |
| [0016](0016-gpu-type-setting.md) | The type of the GPUs is a setting | SETUP, CHECK line 5 |
