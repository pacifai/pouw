# 0004: Work estimated from winning tiles

**Status:** superseded by [0009](0009-commit-then-open.md) and removed in
v0.2.0

The GPU sent only the tiles whose hash fell under a target, as in a lottery,
and the verifier estimated the work from their number. The estimate took an
hour to settle within 3%. A commitment to every tile gives a bound on the work
within seconds. The full record is in
[v0.1.0](https://github.com/pacifai/pouw/blob/v0.1.0/docs/decisions/0004-estimate-work-from-wins.md).
