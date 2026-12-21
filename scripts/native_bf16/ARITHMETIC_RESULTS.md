# What complete native BF16 transcripts imply about computation

**Main result.** There are quantitative lower bounds for several
classes of evaluators, including on a deliberately chosen input with a
weight matrix specialized in advance. Their hypotheses constrain the
evaluator or its input domain. These results give no unconditional
fraction of dense multiplication work for a party that can choose
both operands and the evaluation method.

The [overlapping-input results](OVERLAPPING_INPUTS.md) allow cancellation
and arbitrary overlap of activation dependencies. The finite-state proof
uses no monotonicity condition. It gives an explicit deduction for
additional inputs to shared computations.
The [weight-only check](WEIGHT_ONLY.md) bounds the deduction on selected
segments and separates that arithmetic claim from request freshness.
The [verifier randomness study](VERIFIER_RANDOMNESS.md) asks which
claims about fresh arithmetic follow for provider-chosen requests.
The [reversible accumulator study](REVERSIBLE_ACCUMULATORS.md)
characterizes one code per native state, tests exact changes of scale
and bounds the extra information available in a single 32-bit word.
The [history experiment](HISTORY_STATE.md) proves a conditional bound
on checkpoint queries for a wider accumulator with feedback.
The [individual product study](INDIVIDUAL_PRODUCTS.md) proves
restrictions on recovering products from an aggregate and on separate
additive corrections for the two operands.

The target is the [complete native transcript](TRANSCRIPT_BOUNDS.md#1-definition-and-hardware-assumptions)
of a specified BF16 kernel. It contains every required FP32 accumulator
at a fixed interval in the reduction. The inference outputs must retain
their exact native bits. No change to operands, accumulation order or
inference code is required. The probes in the arguments are mathematical
comparisons on a correctness domain.

## Which bound applies?

| What has been established about the evaluator | What follows |
|---|---|
| One circuit for both operands with local Boolean support laws on binary inputs | [Proposition 1](TRANSCRIPT_BOUNDS.md#3-full-multiplication-count-by-boolean-restriction) gives $mnk$ scalar products, allowing separate monotone preprocessing. |
| One graph for a family of signed weights, with limited weight information entering each scalar gate | [Proposition 2](TRANSCRIPT_BOUNDS.md#4-signed-arithmetic-with-arbitrary-weight-preprocessing) gives $15mnk/16$ products if a 16-bit coefficient enters at a product and at most one row is charged per gate. |
| Fixed weights and fixed graph with known fan-in and output sharing | [Proposition 3](TRANSCRIPT_BOUNDS.md#5-a-graph-specialized-to-a-single-fixed-matrix) bounds combining gates by input dependence. [Proposition 5](TRANSCRIPT_BOUNDS.md#7-a-bound-on-an-individual-execution-with-branching) handles individual paths. |
| Fixed weights and arbitrary sharing, with local preservation of probe magnitudes or ratios | [Theorem 1](SHARED_TRANSCRIPTS.md#2-counting-across-checkpoint-blocks) counts binary combinations by feature multiplicity. [Theorem 2](SHARED_TRANSCRIPTS.md#3-additional-result-for-ordered-reductions) adds an order condition on the reduction. |
| Fixed weights, disjoint raw inputs to each combination, weakly monotone or antitone paths | [Theorems 3 and 4](ORDER_BOUNDS.md) allow rounding ties and count binary combinations even on a data-dependent path after a control deduction. |
| Fixed weights, overlapping inputs, arbitrary arithmetic, 32-bit states at region boundaries | The [state count](OVERLAPPING_INPUTS.md#3-extension-to-arbitrary-scalar-computation-graphs) bounds binary combinations with a deduction for additional inputs. |
| Fixed weights, overlapping inputs, neutral updates when side inputs stay at baseline | The [distance bound](METRIC_BOUNDS.md) counts binary combinations with an explicit deduction for side inputs and exceptions. |
| Fixed weights, overlapping inputs, arbitrary scalar functions, any sharing and fan-in | [Proposition 4](TRANSCRIPT_BOUNDS.md#6-a-bound-using-every-checkpoint) and the per-path extension below count distinct scalar producers. |

The rows have different units and hypotheses. They cannot be added.
A memory write, copying a value, or serializing the transcript contributes
zero. A bound in scalar producers requires an arithmetic implementation
of those producers to give an arithmetic count. In particular, no step
converts a producer or a binary combination to a tensor-core instruction.

## An individual execution without monotone arithmetic

**Proposition 6.** Use the [branching setup and numerical conditions](SHARED_TRANSCRIPTS.md#5-conditional-extension-to-an-actual-path)
through its label recovery lemma only. The weight matrix $W$ is fixed
arbitrarily within the stated range. The unrolled execution may have
any scalar operations, including overlapping input dependencies and
unbounded fan-in. The preprocessor may choose all its constants and
instructions. Freeze any prior state independently of the activation
being evaluated. All activation-dependent control and addresses must
be represented. The same fixed coins must be correct on the actual input
and the probes.

For row $i$ let $C_i$ cover all coordinates with paths to those control
decisions, and let $W^{(i)}$ be the matrix obtained by replacing its
columns indexed by $C_i$ by zero. This is a projection in the proof.
It leaves the model and the checkpoint locations unchanged.

Allow weight-only constants and arbitrary functions of one original
activation for free. Free reuse of an intermediate includes copies and
global sign reversal. All other scalar computations producing new
values are charged. As in Proposition 4, $D_b$ counts distinct padded
weight prefixes up to sign with support of size at least two.
The number of charged scalar producers on this execution satisfies

$$
G_{\rm scalar}\ \ge\ \sum_{i=1}^m D_b(W^{(i)}).
$$

**Proof.** For each unmarked coordinate replace it alone by $2^{80}$.
All these probes follow the original path by the first-different-decision
argument. For each required endpoint compare the numerical state on
each probe to its original value. The label recovery lemma maps each
difference of magnitude below $2^{46}$ to zero. For a larger difference
it uniquely recovers the nearest signed scaled BF16 term and hence the
weight. The map on these observations commutes with sign reversal.
It is applied only to required checkpoint values and their copies.

The resulting vector over unmarked coordinates is exactly the padded
prefix of $W^{(i)}$, embedded in the coordinates of its row. Nonzero
vectors in different rows have disjoint support. A source depending on
at most one activation cannot yield two nonzero entries. If two required
values come from the same operation up to a free sign, their observations
agree up to sign on all the probes, so their decoded vectors do too.
Each retained class thus needs a distinct producer on this very path.
The [distinct output lemma](Capacity.lean) gives the count. It uses no
hypothesis on the way responses propagate through internal gates.

The `path_profiles` function in [weight_profiles.py](weight_profiles.py)
takes a Boolean mask for $C_i$. An all-false mask recovers the full
counts of Proposition 4. A mask covering
every coordinate gives zero. Certifying the mask requires knowledge of
the program. The checker only applies the supplied mask.

## Magnitudes for inference

The table compares **lower bounds per input row** for the two checked
BF16 projections at interval 64. The graph and numerical assumptions in
the corresponding proofs apply independently. For path versions the
table assumes no control-marked coordinates.

| Quantity | Layer 0 output | Layer 20 query, key and value |
|---|---:|---:|
| Reference additions in independent reductions | 16,773,120 | 25,159,680 |
| Binary combinations under the magnitude condition | 14,534,651 | 21,072,519 |
| Binary combinations under the ratio condition | 11,421,845 | 15,264,898 |
| Binary combinations under the disjoint monotone condition | 10,280,373 | 13,670,155 |
| Binary combinations under the 32-bit state condition with zero deduction | 15,007,392 | 22,051,784 |
| Binary combinations under the 32-bit state condition with unknown sharing | 262,054 | 393,174 |
| Binary combinations under the neutral region condition with zero deduction | 15,990,784 | 23,986,176 |
| Scalar producers under Proposition 4 or 6 | 262,144 | 393,216 |

The [parameter study](TRANSCRIPT_BOUNDS.md#8-numbers-for-the-study),
[sharing counts](SHARED_TRANSCRIPTS.md#4-counts-from-the-actual-weights)
and [comparison counts](ORDER_BOUNDS.md#4-counts-for-the-model-samples)
include dimensions, hypotheses and other intervals. One activation row
already covers the single-row case. Under the joint probe domain,
16 rows of the combined projection give at least 218,722,480 binary
combinations by Theorem 3. The work of preprocessing $W$ is free.
Summing over requests requires the stated joint domain or fixed prior
state for the individual proofs. No argument multiplies a bound by the
number of requests merely because a request counter increased.

## Relation to cryptographic assumptions

These arithmetic results are deterministic consequences of the stated
models. They use no assumption about the hardness of producing the
transcript. Three existing types of positive results have different
conclusions.

* [Groth, computational knowledge soundness](https://eprint.iacr.org/2016/260.pdf)
  gives an extractor for a valid witness under the argument's security
  conditions. A relation specifying bit-exact native states can define
  the desired witness. The definition supplies no upper bound on the
  extractor's scalar work relative to the work of a particular prover
  on a particular invocation.
* [Cohen and Pietrzak](https://eprint.iacr.org/2018/183.pdf#page=1)
  establish sequential-query requirements for their proof of sequential
  work construction in the random oracle model. The resource counted
  there is a sequence of oracle queries. Our resource is arithmetic
  contributing to the required native states.
* [Ball, Rosen, Sabin and Vasudevan](https://eprint.iacr.org/2017/203.pdf#page=4)
  give a useful work construction including a non-amortization result
  for random challenges under a fine-grained hardness hypothesis. The
  distribution, computational problem and transformation are material
  to that conclusion. Applying it here would require a reduction that
  handles the specified fixed weights and activation domain, with
  controlled work per request.

A sufficient **conditional transfer** can be stated precisely. Suppose
a transformation converts an accepted execution of cost $c$ into a
generator in one of the covered models. It must give the required
correctness on the entire relevant probe domain, preserve the allowed
preprocessing, and bound generator cost in that model by $\alpha c+\beta$
for this execution, with $\alpha>0$. If the relevant arithmetic theorem
gives $L$, then $c\ge (L-\beta)_+/\alpha$ for nonnegative costs. This
follows directly by composing the inequalities. It is useful only with
an independently proved transformation and cost bounds. We have no such
transformation for arbitrary remote programs. An expected cost on random
inputs would also require a different conclusion from a bound on one
execution.

## Evidence and remaining questions

* The eighteen Lean files check specific lemmas using the standard library.
  The numerical hardware premises, evaluator mapping, classical literature
  results and full compositions remain written arguments. Reproduction
  starts [here](TRANSCRIPT_BOUNDS.md#reproduce).
* The exact counts come from two BF16 weight matrices. They say nothing
  about the reachability of probe inputs throughout an entire model.
  The projections can be chosen adversarially within the domains of the
  theorems. The weight-specific counts may then change.
* A large uniform bound on arithmetic for an unrestricted evaluator,
  an independent way to establish the evaluator hypotheses from a
  remote run, and a conversion to occupied GPU capacity remain open.
  The mathematical results alone warrant no change to work accounting.
