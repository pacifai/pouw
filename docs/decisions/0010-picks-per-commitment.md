# 0010: The number of picks as the committed-tiles setting

**Status:** accepted

## Context

With committed tiles ([ADR 0009](0009-committed-tiles.md)), a hash of the
commitment draws the tiles to open, and a prover can commit again until the
draws miss its false work. A commitment with a share f of its work false
passes (1 - f)^picks of its tries, so the picks set how much false work a
prover with a given number of tries can hide.

The setting could name either end of that: the share to protect, from which
the picks follow, or the picks themselves.

## Decision

The setting is the number of picks, `picks_per_commitment`, 4,414 by
default. The prover and the verifier draw exactly that many.

The share of false work that a count leaves hidden depends on how many tries
the prover is taken to make. It is 1 - 2^(-b / picks) for 2^b tries:

| Picks | 2^40 tries | 2^64 tries | 2^80 tries |
|---:|---:|---:|---:|
| 460 | 5.8% | 9.2% | 11.4% |
| 1,000 | 2.7% | 4.3% | 5.4% |
| 4,414 | 0.63% | 1.0% | 1.2% |
| 10,000 | 0.28% | 0.44% | 0.55% |
| 44,340 | 0.063% | 0.10% | 0.13% |

`summarize` takes 2^64 tries (`GRINDING_BITS`) and credits each commitment
its work less that share. A try costs a hash or two to change the
commitment and one for each draw up to the first that hits false work,
about a hundred at 1%, and every try has to fit in the job's maximum age.
At 10^12 tries a second, 2^64 take seven months.

## Consequences

- The setting is the quantity both sides have to agree on, and the one a
  commitment's cost follows: one opening, its bytes, and one recomputation
  by the verifier for each distinct tile drawn.
- The share a count protects is a reading of the table, under an assumed
  number of tries. A different assumption changes `GRINDING_BITS` and the
  credit, and leaves the draws and every past commitment as they were.
- The count doesn't depend on a commitment's size, so a small commitment is
  opened almost whole, and a large one pays the least per tile.

## Alternatives considered

- A setting for the share of false work to protect, with the picks derived
  from it. It reads as the guarantee, but the guarantee holds only under the
  assumed number of tries, and changing that assumption would change how
  many tiles every prover has to open.
