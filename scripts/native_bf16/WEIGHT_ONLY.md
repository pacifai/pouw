# How much of the arithmetic bound follows from weights alone?

A weight checker can certify **one binary combination per selected
checkpoint** in the [32-bit model](STATE_CAPACITY.md) without learning
the graph. This removes the need to estimate reuse from a specific
implementation. The remaining hypotheses about state width, the class
of operations, the correctness domain and numerical behavior still
matter. There is no conclusion for a party required to be correct only
on one particular pair of operands.

At interval 64 the weight check alone gives **1.56%** of the binary
addition count of separate dense reductions on both sample projections.
The earlier 89.47% and 87.65% results required a zero deduction for
extra inputs. These are lower bounds with different premises. The
percentages give no estimates of achievable computation time.

## 1. Cap on the deduction

Use the [region argument](OVERLAPPING_INPUTS.md#3-extension-to-arbitrary-scalar-computation-graphs).
The graph is fixed once the weights and prior state are fixed. Each
exposed state can take at most $2^{32}$ values. Every binary combination
is charged. Treat copies and unary recodings as free, following the sole
input as primary and giving the step zero extra-coordinate charge.
When counting arithmetic, all charged combinations must be arithmetic.

For one activation row, let the certificate select features $J_t$ and
demand $h_t\ge1$ combinations per selected feature at endpoint $t$.
Set

$$
K=\sum_t h_t |J_t|,\qquad N=\sum_t |J_t|.
$$

The certificate is checked on the weights. The proof of state separation
assigns disjoint segments of regions to these $N$ selected outputs.
For a region $g$ on a segment, let $a_g$ be its binary operation count
and $q_g$ its charge. Use only the extra coordinates needed to reach the
remaining demand at the stopping region. All charges are nonnegative
integers. On the segment for an output at $t$ they sum to exactly $h_t$.

**Claim.** The deduction on the selected segments satisfies

$$
D_{\rm sel}=\sum_{g\ {\rm selected}}(q_g-a_g)_+
\ \le\ K-N,\qquad
G\ \ge\ K-D_{\rm sel}\ \ge\ N.
$$

**Proof.** Any region that has no binary operation is a source or a
unary step and receives zero charge. Every segment has positive demand,
so some region on it has both $q_g\ge1$ and $a_g\ge1$. Hence
$\sum\min(q_g,a_g)\ge1$ on that segment. Across all segments the sum
is exactly $K-D_{\rm sel}$. Disjointness bounds that sum by the total
operation count $G$. This proves both inequalities.

The cap applies to the deduction restricted to selected segments with
the final charge clipped to the remaining demand. The coarser sum over
every region in the graph has no such accounting identity. The upper
bound $K-N$ is a guarantee, with no assertion of tightness. The actual
deduction depends on the evaluator and the chosen partition. A stronger
weight-only floor would require a theorem applying across all the
admitted evaluators.

[StateCapacity.lean](StateCapacity.lean) checks the accounting identity
and inequalities in `BF16StateCapacity.clipped_cap`. The map from the
evaluator to the formal hypotheses and the region disjointness argument
are given in the linked written proofs.

## 2. Recompute the certificate for a graph-independent count

Maximizing $K$ and maximizing $N$ are different objectives. For the
latter, set $h_t=1$ and choose compatible feature sets separately at
each endpoint. Two features must satisfy the
[directional tests](STATE_CAPACITY.md#2-checkable-conditions-and-lower-bound)
on at least two coordinates in each direction. The proof uses the same
scaled weights in both tests.

We can include the first full block for this second certificate. With
$h_t=1$ there are no additional raw reads after a shared last binary
operation, only unary recodings. For different rows or two ordered
endpoints, two supported coordinates before the relevant endpoint
suffice. For the later endpoint we need one supported coordinate
between endpoints as well. Those conditions hold from the first
block on the dense inputs here. Each checkpoint needs at least one
combination by unit response. Thus the same state separation proof
applies with these reduced support requirements. No other part of
the numerical proof changes.

The [checker](prefix_bounds.py) takes the larger of the two valid
counts of selected outputs. It uses the greedy independent set
procedure, so there is no claim that the result maximizes $N$.
For the second certificate the total can never exceed the number
of checkpoints $nk/b$ per row. Even selecting every checkpoint would
give a fraction $k/(b(k-1))$ of the reference binary addition count
by this argument alone.

### Counts per activation row

The first three numeric columns use the original plan that rewarded
large $h_t$. The last column uses the better of the two counts. The
last column must not be subtracted from the original $K$ to obtain
a deduction cap, because the selected outputs can differ.

| Projection | Interval | Original $K$ | Original $N$ | Cap $K-N$ | Weight-only floor |
|---|---:|---:|---:|---:|---:|
| Layer 0 output | 16 | 16,150,400 | 1,018,076 | 15,132,324 | 1,043,228 (6.2196%) |
| Layer 0 output | 32 | 15,724,392 | 506,377 | 15,218,015 | 522,896 (3.1175%) |
| Layer 0 output | 64 | 15,007,392 | 252,252 | 14,755,140 | 262,054 (1.5623%) |
| Layer 20 query, key and value | 16 | 24,171,328 | 1,525,082 | 22,646,246 | 1,565,391 (6.2218%) |
| Layer 20 query, key and value | 32 | 23,459,496 | 755,486 | 22,704,010 | 784,596 (3.1185%) |
| Layer 20 query, key and value | 64 | 22,051,784 | 373,572 | 21,678,212 | 393,174 (1.5627%) |

The [same sample, reference counts and build commands](OVERLAPPING_INPUTS.md#6-reproduce-the-counts)
apply. Rebuild the counter before running the checker. The new final
column of its binary output records the earliest two-direction test
for $h_t=1$. Two runs reproduced all figures and the original plans.
The distinct-producer bound in [Proposition 4](TRANSCRIPT_BOUNDS.md#6-a-bound-using-every-checkpoint)
has a different rule for free unary transformations and a different
unit of cost.

## 3. Freshness has a different role

Let $R$ be a fresh request nonce. For a fixed native kernel and fixed
operands the complete arithmetic transcript is $T_b(X,W)$. Including
$R$ in a signed request or a commitment to this transcript does not
make $R$ an input to that arithmetic. A correctly authenticated nonce
can bind evidence to a request. Its timing scope depends on what the
signer can attest to, as discussed in
[RFC 9334, Section 10.2](https://www.rfc-editor.org/rfc/rfc9334.html#section-10.2).

For a fixed prompt, the prefill logits precede the first sampled token.
With deterministic greedy selection the random seed has no role.
For stochastic sampling driven by a seed, suppose two independent seeds
induce the same distribution over continuations. At depth $t$, write
$p_t(s)$ for the probability of a particular length-$t$ token history
$s$, including a termination marker if needed. Then

$$
\Pr[\text{histories match through }t]=\sum_s p_t(s)^2 .
$$

This follows by independence and summing the disjoint events of both
histories equaling $s$. In particular, the first different emitted token
can affect the **following** forward pass. Different histories do not
guarantee different intermediate values or give a bound on arithmetic
sharing inside the evaluation of any one product.

[vLLM describes zero temperature as greedy selection](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/)
and [documents prompt prefix reuse](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).
Our [matched serving benchmark](serving.py) additionally overwrites sampled
IDs with a prescribed history. Its decode path is unsuitable for measuring
seed-induced variation.

Including a nonce in the actual prompt can change prefill from the point
of insertion onward under causal attention. It changes the inference
input and can change its output. None of these mechanisms supplies a
bound on the extra coordinates entering a computation region. A system
can bind each request to its declared prompt, token policy and transcript,
and reject duplicate request identifiers, while keeping the arithmetic
bound as a separate claim.
