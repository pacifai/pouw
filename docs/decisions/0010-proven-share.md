# 0010: One setting for security against cost, the proven share

**Status:** accepted

## Context

A prover derives its picks before it sends anything, so it can change a false
tile's hash and commit again until the picks miss its false tiles. The number
of picks, the false work that a commitment can hide, and the tries that a
prover is taken to make are one relation.

## Decision

The setting is `proven_share`, the part of a commitment's work that must be
proven for it to earn credit, 0.99 by default. The number of picks follows: at
`proven_share` = p, the smallest count for which p^picks is under 2^-64.

| `proven_share` | Picks |
|---:|---:|
| 0.95 | 865 |
| 0.99 | 4,414 |
| 0.999 | 44,340 |
| 0.9999, the largest allowed | 443,593 |

The 2^64 tries are a constant, `GRINDING_BITS`. A try costs about a hundred
hashes and has to fit in the key's maximum age. At 10^12 tries a second, 2^64
take seven months.

## Evidence

`tests/test_commitment.py` tests the counts in the table. In
`tests/test_check.py`, a prover makes a quarter of its tiles false and commits
again until every pick misses them. It passes, and is credited less than the
work it did.

## Consequences

- A larger share costs the prover an opening and the verifier a recomputation
  for each added pick.
- Both sides need the same setting, or they derive different picks.
