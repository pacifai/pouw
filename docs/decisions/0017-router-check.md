# 0017: The declared router has to choose an expert tile's rows

**Status:** accepted

## Context

A mixture-of-experts layer has a router: a small matrix with a row for each
expert. It multiplies a row of activations, and the experts with the largest
products take the row. [Record 0014](0014-expert-tiles.md) has the prover
commit to who took which row, and checks the work, but not the choice. A
prover could send rows to any experts and earn as much.

The verifier has what it needs. An opened tile shows whole rows of `A`. In
vLLM the router and the experts get the same tensor: the runner calls the
router on `hidden_states`, and passes the same `hidden_states` to the experts,
where upstream's plugin quantizes it. There is no norm or scaling between
them.

The opened row has 8 bits for each value, and the server's router saw it in
bf16. When two experts' products are almost equal, the 8-bit row can favor the
other one.

## Decision

- The verifier declares each layer's router from the checkpoint, and refuses a
  checkpoint whose experts have none. The router isn't declared as a matrix
  to earn credit with.
- `experts_per_row` in `pouw.toml` is the number of experts that take each row.
- For each row of an opened expert tile, the verifier multiplies the row by the
  router. It refuses the tile if `experts_per_row` other experts are ahead of
  the tile's expert by more than the tolerance.
- The tolerance is 8 standard deviations of the difference that rounding makes.
  The verifier computes it for each row and pair of experts, from the largest
  value in each block of eight and from the two experts' weights. A model
  needs no setting of its own.
- A block's rounding error is taken from its largest value and not from its
  scale. Otherwise a prover could write small codes with a large scale, and
  widen the tolerance until every expert passes.

## Evidence

Simulated rows, routed in bf16 and checked in 8 bits: 32 experts with 2,048
inputs, 128 with 2,048 and 256 with 3,072, 8 to a row, with random weights.
Variants have a few very large activations, or experts whose weights are
alike.

| | |
|---|---|
| Honest choices that the 8-bit row would make otherwise | 0.3% to 0.7% |
| The farthest that one of about 500,000 honest choices was behind | 3.0 standard deviations |
| Other experts that pass for a row, on average | 0.5 to 1.1, of 24 to 248 |

`tests/test_router.py` repeats a smaller version. `tests/test_experts.py` has
provers that make the choice up, and that move one row. No GPU's choice has
been checked. `scripts/moe_gpu_test.py` does that on a B200 or a B300.

## What a cheating prover gains

From the tolerance, a different answer and no less work. It can swap an expert
for another whose product is almost the same, which happens for about one
choice of a row. Every expert's tile costs the same.

## What the check doesn't show

- **Where the row came from.** The expert fits the row. That the row is the
  output of the layer before isn't checked, for these layers or for dense ones.
  A prover that makes up its rows can run the router on them and pass.
- **That a row went to all of its experts.** A prover can leave a row out of an
  expert's list. It claims less work, and earns less.
- **The router's own multiplication, and the experts' second one,** by their
  down matrices. They have no noise and earn nothing.
- **Real routers.** The simulated weights and activations are random. A
  published model's products may be nearly equal more often, or less. The
  tolerance follows each row's own rounding, so honest rows should pass there
  too, but the share of other experts that pass can be another one.

## Consequences

- One wrong row in a picked tile refuses the tile, and the commitment earns
  nothing.
- The errors of a row with very large values aren't independent, and could in
  principle add up past the tolerance. None did in the simulations with such
  values.
- Only routers that take the largest products are covered. Those that add a
  bias, or choose within groups of experts, as some published models do, and
  models that transform the row between the router and the experts, need more.
- A server that keeps copies of busy experts, or holds them in another order,
  isn't covered.

## Alternatives considered

- **No tolerance.** Up to 0.7% of honest choices would fail, and nearly every
  honest commitment with them.
- **The largest error that rounding can make.** No honest row could ever fail,
  but 2.5 to 7 other experts would pass for each row.
- **Open the bf16 row.** The noise and the hash are made from the 8-bit row, so
  the bf16 one would need a commitment of its own.
