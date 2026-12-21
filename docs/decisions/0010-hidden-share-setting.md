# 0010: Settings name a trade-off between overhead and security

**Status:** accepted

## Context

The config file is where someone reads the protocol's trade-offs without
reading the code. With committed tiles
([ADR 0009](0009-committed-tiles.md)), a hash of the commitment draws the
tiles to open, and a prover can commit again until the draws miss its false
work. A commitment with a share f of its work false passes (1 - f)^picks of
its tries. So three numbers are one relation: the picks, the share of false
work a commitment can hide, and the tries a prover is taken to make.

## Decision

A setting names what its value buys, and a number that follows from others
is derived, not set.

For committed tiles the setting is `max_hidden_share`: the largest share of
a commitment's work that could be false and go uncaught, 0.01 by default.
The picks follow from it, as the smallest count at which such a commitment
passes one try in 2^64.

| `max_hidden_share` | Picks, each a tile opened and recomputed |
|---:|---:|
| 0.05 | 865 |
| 0.01 | 4,414 |
| 0.001 | 44,340 |

The 2^64 tries are a constant in the code, `GRINDING_BITS`. A try costs
about a hundred hashes at 1%, and every try has to fit in the job's maximum
age. At 10^12 tries a second, 2^64 take seven months.

The verifier's limits on the size and number of commitments stay constants
too. They bound what a flood of claims costs the verifier, and move neither
overhead nor security.

## Consequences

- One setting carries the trade-off. A smaller share is a stronger bound,
  and costs the prover an opening and the verifier a recomputation for each
  added pick.
- The prover and the verifier derive the same count only with the same
  setting and the same constant.
- The count doesn't depend on a commitment's size, so a small commitment is
  opened almost whole, and a large one pays the least per tile.
