# Counting binary combinations using comparisons alone

For a fixed weight matrix we can allow **rounded nonlinear transformations**
on shared results without requiring preservation of magnitudes or ratios.
We use an independent structural condition. Each output reduction combines
disjoint sets of activation coordinates. The same intermediate value may
feed any number of other outputs. A downstream operation may reverse
the order of its inputs or map distinct values to a tie.

For the two model projections, at checkpoint interval 64, the resulting
lower bounds are **61.29% and 54.33%** of the binary additions in
independent dot products. These count arithmetic combinations under the
model below. Exact transcript bits alone do not establish that a program
belongs to this model.

## 1. Computation and numerical conditions

Use the [native BF16 transcript](TRANSCRIPT_BOUNDS.md#1-definition-and-hardware-assumptions)
including all intermediate FP32 states at the specified boundaries. There
are $m$ input rows, $n$ features and $k$ reduction coordinates. Each
weight is zero or has magnitude in $[2^{-33},1]$. No distribution on
the weights is needed. Preprocessing of the entire fixed weight matrix
can be unbounded and can choose the graph. Count binary combinations of
activation-dependent scalars. Reuse, copies, unary arithmetic, constants,
weight preprocessing and output storage cost zero in this count.

First consider a fixed graph. Section 5 gives the per-execution version
with control flow and nonzero baseline inputs. We use the following
conditions on the evaluator.

1. A source depends on at most one raw activation. At every binary
   combination the two children have disjoint sets of raw activation
   ancestors. Count **syntactic** ancestors, including coordinates
   whose influence may disappear at a later step. The sets of different
   outputs may overlap arbitrarily.
2. Fix the other child at its baseline value. As the remaining scalar
   varies on the probes below, the operation is weakly increasing or
   weakly decreasing, with one orientation per edge for all these probes.
   Unary transformations satisfy the same condition. Equal arguments
   have equal results in this ordering. Each scalar has a fixed total
   order on everything observable by subsequent operations. At the
   endpoints this order respects strict numerical inequalities.
   It can distinguish the two encodings of zero.
3. The graph produces the exact required scalars on the stated domain.
   The same graph executes on the request being counted. All binary
   combinations are arithmetic in the cost model. A wide
   instruction requires a justified scalar decomposition to use this
   unit of cost.

The first condition is the disjoint variable structure used by
[Find et al. for SUM circuits](https://arxiv.org/pdf/1304.0513#page=2).
We require disjointness at every binary operation. The second condition
is motivated by fixed trees of rounded binary additions and multiplication
by fixed signed coefficients. [Mikaitis, Theorems II.1–II.3](https://eprints.whiterose.ac.uk/id/eprint/209513/8/Monotonicity_of_Multi-term_Floating-Point_Adders.pdf#page=6)
derives the relevant monotonicity properties and discusses the separate
case of multi-term adders. Neither condition follows from the instruction
name on a GPU.

### A finite set of probes

At an all-zero baseline, consider replacing one activation by

$$
\pm (p/128)2^h,\qquad p\in\{128,\ldots,255\},\quad
h\in H=\{-18,-17,-15,-12,-5,2,9,13,17,18\}.
$$

There are 2,560 values per coordinate. Require correctness on this domain
and the **isolated product property** for the native target. Each prefix
observes numerical zero when its only nonzero activation is absent or
has zero weight. Otherwise it observes the single exact product. This
is plausible for normal products with at most 16 significand bits and
magnitudes in $[2^{-51},2^{19})$ in FP32. The local behavior remains an
explicit assumption on the target, including subsequent additions of
zeros. In comparisons at the endpoint we can collapse signed zeros
to numerical zero by a final weakly increasing map. Section 5 uses a
different set of probes and an error inequality.

These are mathematical inputs to the same function. No second evaluation
or operand perturbation is performed in serving.

## 2. What a shared intermediate can transmit

Let $D_g$ be the raw activation ancestors of scalar $g$. For an output
prefix $o$ reached from $g$, define its **active set at the gate** by

$$
S(g,o)=D_g\cap\{(i,r): i\text{ is the row of }o,\ r<e_o,\
W_{j_o r}\ne0\}.
$$

Here $j_o$ and $e_o$ denote the feature and prefix endpoint. On single
coordinate probes in $D_g$, every other input along the path from $g$
to $o$ stays at baseline by disjointness. A nonempty $D_g$ cannot reach
both children of any later combination. Thus the output on those probes
is a weakly monotone or antitone function of that one scalar. This
factorization is the only use of the two structural conditions in the
comparison argument.

**Lemma 1.** All nonempty $S(g,o)$ for one $g$ are equal.

**Proof.** Suppose coordinate $r$ is active in the first output and
absent in the second. Let $s$ be any active coordinate for the second.
In the first output, the probes $+2^{18}$ and $-2^{18}$ at $r$ give
opposite values of magnitude at least $2^{-15}$. The probe $2^{-18}$
at $s$ gives a value strictly between them. Its value at $g$ must
therefore lie strictly between the two corresponding values at $g$,
in one orientation or the other. The second output is zero on both
outside probes. Weak monotonicity forces zero on the middle probe too,
contradicting activity at $s$. Exchange outputs for the other inclusion.

**Lemma 2.** Take two coordinates $r,s$ active in a gate for several
features. All such features have the same sign of $W_{jr}/W_{js}$.
Their ratio magnitudes occupy at most two consecutive positions in the
sorted set

$$
\mathcal R=\{ 2^d p/q:128\le p,q\le255,\ p,q,d\in\mathbb Z\}
\cap [2^{-33},2^{33}].
$$

**Proof.** Orient each output by multiplying it by the sign of its
coefficient at $r$. Every oriented output strictly prefers the positive
probe at $r$ to the negative one. Since each is a monotone or antitone
function of $g$, they have a common orientation with respect to $g$.
No two of them can give opposite strict comparisons on any two probes
in $D_g$. Comparing the two signs at $s$ gives agreement of the ratio
signs.

All magnitudes of interest belong to $\mathcal R$. If two of them have
a test value $2^d p/q$ strictly between them, choose $h_s,h_r\in H$ with
$h_s-h_r=d$. Such exponents exist because $1/2<p/q<2$, hence
$-33\le d\le33$, and the ten exponents realize every difference from
$-36$ to $36$. Compare a positive probe of magnitude $(q/128)2^{h_r}$
at $r$ with a probe of magnitude $(p/128)2^{h_s}$ at $s$, choosing its
sign to make the oriented product positive. The larger oriented product
is at $r$ precisely when the feature ratio magnitude exceeds the test
value. The two outputs would give opposite strict comparisons. Thus
no such intermediate value exists. Ties are allowed, which is why
consecutive positions remain possible.

## 3. The lower bound

For a given coordinate pair and sign, let $f_x$ be the number of
features with ratio magnitude at rank $x$ in $\mathcal R$. Use zero
for missing buckets. For a feature $j$ with rank $x$ put

$$
c_j(r,s)=f_x+\max(f_{x-1},f_{x+1}).
$$

By Lemma 2 this bounds the entire number of active features using any
one gate that contains the pair. The pool can include one adjacent bucket
on either side. It cannot include both at once.

For block $t$ and feature $j$, let $P_{jt}$ consist of the current
indices plus the immediately preceding index if it exists, keeping only
nonzero weights. For $\ell=1,\ldots,n$ choose a subset
$A_{jt\ell}\subseteq P_{jt}$ such that each pair in it has
$c_j(r,s)\le\ell$. At $\ell=n$ take all of $P_{jt}$. Set

$$
N_{t\ell}=\sum_j (|A_{jt\ell}|-1)_+,\qquad
L_t=\frac{N_{tn}}n+\sum_{\ell=1}^{n-1}
\frac{N_{t\ell}}{\ell(\ell+1)},\qquad (x)_+=\max(0,x).
$$

**Theorem 3.** Every fixed graph obeying Section 1 uses at least

$$
G\ \ge\ m\sum_t \lceil L_t\rceil
$$

binary combinations on each invocation, even for deliberately chosen
inputs.

**Proof.** For a fixed prefix, the active sets of the two children
union to the active set of their parent. At the output they contain
every selected coordinate by correctness on probes. A gate containing
two selected coordinates must include at least one current coordinate.
Lemma 1 then fixes its row and latest active block for every nonempty
use, irrespective of unused ancestors. Lemma 2 bounds the number of
incident features for each selected pair. Apply the
[union and incidence count](SHARED_TRANSCRIPTS.md#2-counting-across-checkpoint-blocks)
with these active sets. In detail, each selected set of size $d$
needs at least $(d-1)_+$ binary joins. Each such join has at most
$\ell$ incident features. A gate incident to $q$ features contributes
$1/q$ per incidence. Summing
$1/q=1/n+\sum_{\ell=q}^{n-1}1/(\ell(\ell+1))$ gives $L_t$
for each row and block. Round up separately on these disjoint groups.

As in the [repeated request argument](SHARED_TRANSCRIPTS.md#repeated-requests),
$m$ can be the joint number of activation rows over several requests
when the entire program has the corresponding common probe domain.
This charges no part of fixed model compilation to the requests.

## 4. Counts for the model samples

The [checker](sharing_bounds.py) used the [same two BF16 projections](SHARED_TRANSCRIPTS.md#4-counts-from-the-actual-weights),
file SHA-256
`a1ef3ede190084d14d5d96d90bea631fb5def9bfb922d4585f58359d9621789a`.
The full reference is $n(k-1)$ binary additions per activation row,
where $k=4096$ and $n$ is 4,096 or 6,144 respectively. Two independent
runs of the checker produced identical integers.

| Projection | Reference | Interval 16 | Interval 32 | Interval 64 |
|---|---:|---:|---:|---:|
| Layer 0 output | 16,773,120 | 13,151,949 (78.41%) | 11,768,884 (70.17%) | 10,280,373 (61.29%) |
| Layer 20 query, key and value | 25,159,680 | 18,234,531 (72.48%) | 15,998,573 (63.59%) | 13,670,155 (54.33%) |

The checker assigns consecutive integer ranks to the 13,231 distinct
normalized significand ratios per power-of-two interval, with a gap
between signs. The calculation is exact. As in the
[earlier checker](SHARED_TRANSCRIPTS.md#exact-computation), it computes
greedy subsets up to threshold 12, retains the best applicable size
until the last threshold, and uses all coordinates there. Larger
independent sets could strengthen the result.

**Extra condition on reduction order.** If active child sets concatenate
in input order, the [boundary argument](SHARED_TRANSCRIPTS.md#3-additional-result-for-ordered-reductions)
also applies. For each original adjacent coordinate pair and ratio sign,
a run of $d$ consecutive occupied ranks requires at least $\lceil d/2\rceil$
different joins by Lemma 2. No join covers two runs. Lemma 1 fixes the
active set and hence the child boundary for a shared join. Summing over
these pairs gives **16,014,173 (95.48%)** and **23,460,452 (93.25%)**.
This separate result uses the final prefixes in the fixed graph.
The monotone response assumption places no such order on the reduction
indices by itself.

All percentages compare scalar **binary combinations**. No count of
multiplications, fused instructions, utilization or elapsed time is
inferred. The tables require the fixed-graph hypotheses. They describe
two projections, with no extrapolation to the remaining layers.

## 5. Extension to an individual execution

We can replace the common graph over all requests with a graph selected
by the particular input. The proof requires correctness after changing
one coordinate by a potentially large amount. All claims here concern
**intervals 16, 32 and 64** and
the immediately preceding coordinate as the only older index.

Assume $k\le2^{14}$, $|X_{ir}|\le2^{10}$ and the weight range of
Section 1. Fix prior state independently of this input, including any
model preprocessing. Fix coins for which the stated correctness holds.
The probes replace a single activation with

$$
\pm (p/128)2^{106+h},\qquad 128\le p\le255,\quad h\in H .
$$

These values are normal BF16 numbers. Require exact correctness at the
actual input and these probes. The target need only satisfy the following
local error hypothesis on the relevant inputs, in place of the isolated
product property. Assume finite states and

$$
\left|H_g(s)-s-\sum_{\text{step}}p_r\right|
\le 2^{-20}\left(1+|s|+\sum_{\text{step}}|p_r|\right),
$$

where $p_r$ denotes an exact product in a 16-term step. The proof does
not assign an internal rounding order to the native instruction.

As in the [branching model](TRANSCRIPT_BOUNDS.md#7-a-bound-on-an-individual-execution-with-branching),
mark in $C_i$ every coordinate of row $i$ with a data path to an executed
decision, address, predicate, routing choice or termination check.
Use immutable versions of all data, with no implicit state. A replacement
outside these sets cannot change the path. A first differing decision
would have identical inputs. Freeze marked inputs and require the
disjointness and weak order conditions of Section 1 on the remaining
graph at the **actual** sibling baselines, over all the unmarked probes.

**Theorem 4.** Under these conditions the actual path has at least

$$
G\ \ge\ \sum_{i,t}
\left(\lceil L_t\rceil-\sum_j|P_{jt}\cap C_i|\right)_+
$$

binary combinations. Here $L_t$ is the original weight-only value of
Section 3. In particular a shape-only schedule with empty $C_i$ gets
the entire first table in Section 4 under these numerical and graph
hypotheses.

### Recovering active sets

Let $T$ be the exact contribution of the changed coordinate to one
prefix, or zero if absent. Let $U$ be the observed numerical value at
that prefix on the changed input. For nonzero $T$ we have
$2^{55}\le |T|<2^{125}$. The other absolute products sum to at most
$2^{24}$. The [error recurrence](SHARED_TRANSCRIPTS.md#5-conditional-extension-to-an-actual-path)
over at most 1,024 groups gives

$$
\begin{aligned}
T=0 &\implies |U|<2^{25},\\
T\ne0 &\implies |U-T|\le 2^{24}+(|T|+2^{24}+1)/1023<|T|/512 .
\end{aligned}
$$

An original prefix also has magnitude below $2^{25}$. Therefore each
active unmarked coordinate requires a path to its output.

Lemma 1 still holds with unmarked sets. Use the probes $\pm2^{124}$
at a coordinate active in the first output alone and $2^{88}$ at a
coordinate active in the second. In the first output, the outside terms
have magnitude at least $2^{91}$ and opposite signs. The middle term has
magnitude at most $2^{88}$. The strict sandwich survives the error bound.
In the second output both outside results have magnitude below $2^{25}$,
so the middle result must too. Its active term has magnitude at least
$2^{55}$, a contradiction. The signs of the two opposite probes also
establish the common orientation used in Lemma 2.

### Preserving strict comparisons in the local window

For a probe on a coordinate in $P_{jt}$, start just before the group
containing the changed coordinate. At most five groups remain through
this endpoint. The starting state has magnitude below $2^{25}$. The
sum of the absolute values of the remaining other products is at most
$2^{24}$. In the suffix use the actual incoming state as the exact
initial value, so $E_0=0$ for the new error recurrence. Put
$A=|T|+2^{26}+1$. The triangle inequality yields
$2^{20}E_{g+1}\le (2^{20}+1)E_g+A$. Thus
$(2^{20}-g)E_g\le gA$ by the same induction. For nonzero $T$,

$$
|U-T|\le 2^{26}+\frac{5(|T|+2^{26}+1)}{2^{20}-5}
<\frac{|T|}{200000}.
$$

Each positive product magnitude is an integer at most $255^2=65025$
times a power of two. For two such values $0<x<y$, divide by the
smaller of their two power-of-two units. Both values are then integers
and at least one is at most 65,025. Their difference is at least one
unit. Hence

$$
x+y\le130051(y-x).
$$

Since $1/200000<1/130051$, the total admissible error in two observed
values is strictly smaller than their gap. All strict tests in Lemma 2
survive. The factor $2^{106}$ cancels from each test ratio. No decision
is needed on product ties.

### Removing the marked coordinates

At every threshold delete the marked coordinates from each chosen subset.
This reduces its join count by at most $|P_{jt}\cap C_i|$. Lemma 1 gives
unique row and block assignment on the remaining active sets. The local
comparison proof supplies the same multiplicity bound for each remaining
pair. The threshold coefficients, including $1/n$, sum to one. The
same integer loss therefore bounds the deduction before or after taking
the ceiling. This proves Theorem 4.

The deduction can consume the whole bound. We have no estimate of it
from the weights alone. Applying the result to a model layer also requires
a justification of its probe domain. Correctness only on the hidden
states actually reached during one inference does not imply correctness
on the compared inputs.

## 6. Verification

[Order.lean](Order.lean) proves the sandwich and orientation statements
for two weakly ordered functions of a shared value, the exponent
difference table, the adjacent rank conclusion and the feature count
from two adjacent buckets. Finite scalar orders can be represented by
integer ranks for these comparisons. [ProbeOrder.lean](ProbeOrder.lean)
proves the local margin and product spacing lemmas, using the recurrence
invariant of [ProbeLabels.lean](ProbeLabels.lean). [Sharing.lean](Sharing.lean)
supplies the combinatorial counting lemmas.

The mapping of an evaluator to these hypotheses, the numerical model,
the deductions, and the link between weights and the checker remain
written arguments. The Python tests compare the checker with direct
rational enumeration on smaller matrices. The proof files do not certify
the GPU, the checker or an end-to-end execution.

From the repository root with the [study dependencies](README.md#run-locally)
and the BF16 sample, run the following.

```sh
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/Order.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/ProbeOrder.lean
python -m pytest -q scripts/native_bf16
python scripts/native_bf16/sharing_bounds.py data/native.safetensors --rules order --periods 16 32 64
```
