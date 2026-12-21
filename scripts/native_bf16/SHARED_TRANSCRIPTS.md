# Lower bounds with unrestricted sharing between outputs

[The first fixed-weight argument](TRANSCRIPT_BOUNDS.md#5-a-graph-specialized-to-a-single-fixed-matrix)
charges an intermediate calculation up to $h$ times and needs an upper
bound on $h$. Here we allow any number of downstream uses. The replacement
condition concerns how each gate carries the responses to individual inputs.

**Result.** For a fixed signed BF16 weight matrix, Theorem 1 lower-bounds
the number of binary arithmetic combinations required by a complete
accumulator transcript. Subject to the finiteness and unit-response
conditions, weights can be chosen arbitrarily, preprocessed without a
cost limit, and used to choose the graph. Gates may feed any
number of features, rows, requests and checkpoints. The bound is specific
to the weights and to a class of evaluators. It does not assert a uniform
positive fraction for every matrix and every program.

For the two sample Llama 3.1 8B matrices at interval 64, the bound is
**86.65% and 83.76%** of the usual count of binary combinations in the
magnitude model. In the ratio model the figures are **68.10% and 60.67%**.
These fractions have no interpretation as fractions of elapsed GPU time,
tensor-core work, power, or verified capacity. The [comparison proof](ORDER_BOUNDS.md)
replaces the local magnitude and ratio laws with weak monotonicity and
disjoint raw activation dependencies at each combination.

## 1. Model and observable labels

Use $X$ with $m$ input rows of length $k$, and $W$ with $n$ weight rows
of length $k$. A feature is one output column. The target includes every
live FP32 accumulator at the end of each block of $b$ terms, including the
last partial block. Its arithmetic is the [actual native transition](TRANSCRIPT_BOUNDS.md#1-definition-and-hardware-assumptions).
We require exact equality to that target and the stated local numerical
and graph conditions. The serving model keeps its native accumulation order.

First take one fixed scalar dataflow graph for $W$, correct on all zero
and unit activation probes. Any deterministic program in this class runs
the same graph for every input, including deliberately chosen inputs.
The proofs use the full domain of correctness. They do not call for
rerunning the kernel or modifying the model. Section 5 treats a single
execution of a program with conditional branches.

For each gate $g$ and activation coordinate $u=(i,r)$ define its response

$$
z_g(u)=g(e_u)-g(0).
$$

The subtraction compares two finite values mathematically. Define the
support as the set of coordinates having nonzero response. Unit response
of the target says that the prefix ending at $e$ for row $i$, feature
$j$, has response $W_{jr}$ on $(i,r)$ with $r<e$, and zero elsewhere.
This uses just one nonzero product per probe. We do not assume linearity
on dense inputs. The [sample checks](weight_profiles.py) exclude
nonfinite and subnormal weights.

### Assumptions on the evaluator

* A source has support of size zero or one. Constants, preprocessed
  weights and arbitrary functions of one raw activation are allowed at
  no cost. Reuse of a result is free.
* A binary combining step has output support equal to the union of its
  child supports. The sets may overlap. Unary steps preserve support.
  Charge one for each binary combination. A wider operation needs a
  justified decomposition before counting scalar combinations.
* Fix **one law for the entire graph**. Apply it on every edge from child $v$ to
  parent $g$, also for free transformations. Require the law only on the
  child's support.

| Law | Edge condition | Label of a pair $r<s$ in feature $j$ |
|---|---|---|
| Magnitude | Each response keeps its absolute value. Signs can vary by coordinate. | $(\lvert W_{jr}\rvert,\lvert W_{js}\rvert)$ |
| Ratio | $z_g(u)=a_{vg}z_v(u)$ with one nonzero real factor common to the edge. | The exact signed ratio $W_{jr}/W_{js}$ |

Both entries must be nonzero. Use the raw coordinate pair as part of
the label. Neither law contains the other. One permits arbitrary signs.
The other permits a common rescaling. A ratio must be preserved exactly on
the probes, even if the program uses rounded arithmetic elsewhere.

A motivating case is a sum of separately weighted terms that vanish
at zero, with disjoint activation supports at each merge. On a unit probe each addition transmits
the only nonzero child unchanged if adding zero is exact. Arbitrary
permutations and shared partial sums are allowed. The ratio law also
covers rescaling an entire partial result where all its probe responses
scale by exactly the same factor. These conditions apply to the actual
evaluator. Correct output bits alone do not establish them.

## 2. Counting across checkpoint blocks

Fix row $i$ and block $t$. Write $R_t$ for the current reduction indices
and include **at most one** extra coordinate from earlier blocks. The
checker uses the last index immediately preceding the block. For feature
$j$ let $P_{jt}$ be this set after deleting indices with zero weight in
feature $j$. With dense weights the extra coordinate restores one required
connection to prior work at each block after the first.

For a pair $r,s$ in $P_{jt}$, let $c_j(r,s)$ count all features whose two
weights are nonzero and have the same pair label at these coordinates as
feature $j$. Include $j$ itself. The count ranges over all features, even
those for which we choose different pairs later.

For every threshold $\ell=1,\ldots,n$ choose any subset
$A_{jt\ell}\subseteq P_{jt}$ in which **every pair** has $c_j(r,s)\le\ell$.
This is an independent set in the graph joining pairs with multiplicity
above $\ell$. Take all of $P_{jt}$ at $\ell=n$. Define

$$
N_{t\ell}=\sum_{j=1}^n \max(0,\,|A_{jt\ell}|-1),\qquad
L_t=\frac{N_{tn}}{n}+\sum_{\ell=1}^{n-1}
\frac{N_{t\ell}}{\ell(\ell+1)}.
$$

**Theorem 1.** In either model the total number $G$ of binary combining
steps required in the online graph satisfies

$$
G \ \ge\ m \sum_t \lceil L_t\rceil .
$$

There is no factor limiting the number of outputs reached by a gate.

### Proof

**Assigning gates to blocks.** Take binary gates in the ancestor graph
of the prefix for $(i,j,t)$ that carry at least two coordinates of $P_{jt}$.
There is at least one current coordinate since at most one is old.
Support is preserved all the way to the prefix, so a gate here contains
no later coordinate or other activation row. Its latest supported block
is exactly $t$ and it belongs to just one row. A gate shared across
different prefixes therefore gets counted at only one pair $(i,t)$.

**Counting uses.** For fixed $(i,t)$ create one incidence $(g,j)$ for
each such gate and feature, regardless of the number of paths. Let $q_g$
be the number of incident features. The label of every pair in the
gate's support propagates unchanged to all its incident features. Hence
$q_g\le c_j(r,s)$ for each such pair. This holds even if different
features select different sets of pairs.

**Counting unions.** Restrict the ancestor graph of one prefix to the
coordinates in $A_{jt\ell}$. Sources give empty sets or singletons.
The root contains every selected coordinate. If there are $d$ selected
coordinates, at least $\max(0,d-1)$ distinct binary unions have a result
containing two or more selected coordinates.

To see this, contract unary edges and trace a list of required sets
backwards from the root.
Process each reached union once in reverse topological order, replacing
all its uses at once by its two predecessors. A replacement increases
the list length by at most one. Stop tracing any empty or singleton set.
The remaining list must cover all $d$ coordinates. This proof permits
overlapping supports and repeated use of a gate. Each counted union
contains a selected pair, so its $q_g$ is at most $\ell$.

Summing over features gives at least $N_{t\ell}$ incidences with
$q_g\le\ell$. The selected subsets for different thresholds need not be
nested.

**Charging once.** Give each incidence price $1/q_g$. A gate receives
total price one. The identity

$$
\frac1q=\frac1n+\sum_{\ell=q}^{n-1}
\left(\frac1\ell-\frac1{\ell+1}\right)
$$

and the incidence counts give total price at least $L_t$. Round up once
per disjoint row and block, then sum. This proves Theorem 1.

### Repeated requests

If the graph is specialized to $W$ and handles several activation
matrices, concatenate their input coordinates, keeping request and row
indices distinct. Any counted gate lies in one row by support propagation.
The same proof gives the sum of the row bounds. It requires correctness
on the joint probe domain. With separately compiled calls one can
instead apply the argument to each call when prior state is fixed
independently of its activation and all needed probes are legal there.
There is no assumption of statistically independent requests or random
weights.

## 3. Additional result for ordered reductions

**Theorem 2.** Assume also that after ignoring empty supports, each
combination in the unrolled tree for a final output joins two disjoint
sets in input order. This permits arbitrary parenthesization preserving
leaf order. For each neighboring pair $r,r+1$ in the original reduction,
count the distinct labels among features with both weights nonzero.
The sum of these counts, multiplied by $m$, lower-bounds $G$.

**Proof.** In an ordered binary tree each adjacent boundary is first
joined at exactly one internal occurrence. Its left child's last index
and right child's first index identify that boundary. The gate's own
support and its two child supports fix the row and boundary. Its pair
label is transmitted to every final output using it. A gate therefore
accounts for at most one distinct required combination of row, boundary
and label, even with unrestricted sharing. Counting only originally
neighboring nonzero pairs is conservative when zeros occur.

Theorem 2 only needs the final prefix. Theorem 1 needs the intermediate
prefixes and allows arbitrary order. The [PTX instruction specification](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#asynchronous-multiply-and-accumulate-instruction-wgmma-mma-async)
does not establish ordered scalar reductions inside a tensor instruction.
We do not assume Theorem 2 when reporting the arbitrary-order result.

## 4. Counts from the actual weights

The [checker](sharing_bounds.py) uses the two Llama 3.1 8B
[BF16 sample projections](README.md#run-locally), file SHA-256
`a1ef3ede190084d14d5d96d90bea631fb5def9bfb922d4585f58359d9621789a`.
Both have $k=4096$. Layer 0 has $n=4096$ and layer 20 has $n=6144$.
All 41,943,040 entries were normal and nonzero. The reference
count per input row is $n(k-1)$, the number of binary additions in separate
dot products, without counting their multiplications.

| Projection | Interval $b$ | Magnitude, any order | Ratio, any order |
|---|---:|---:|---:|
| Layer 0 output | 16 | 15,910,465 (94.86%) | 14,151,421 (84.37%) |
| Layer 0 output | 32 | 15,335,303 (91.43%) | 12,903,727 (76.93%) |
| Layer 0 output | 64 | 14,534,651 (86.65%) | 11,421,845 (68.10%) |
| Layer 20 query, key and value | 16 | 23,423,069 (93.10%) | 19,772,046 (78.59%) |
| Layer 20 query, key and value | 32 | 22,393,013 (89.00%) | 17,646,683 (70.14%) |
| Layer 20 query, key and value | 64 | 21,072,519 (83.76%) | 15,264,898 (60.67%) |

Under the extra order condition the distinct-boundary counts are independent
of the checkpoint interval.

| Projection | Reference combinations | Magnitude, ordered | Ratio, ordered |
|---|---:|---:|---:|
| Layer 0 output | 16,773,120 | 16,651,002 (99.27%) | 16,301,202 (97.19%) |
| Layer 20 query, key and value | 25,159,680 | 24,897,617 (98.96%) | 24,019,558 (95.47%) |

The bounds here count a binary merge once. They do not price general scalar
operations as multiply-adds. The numbers apply to the specified projections
only. They are computed certificates under the graph assumptions, with no
measurement of inference latency or GPU execution. The two columns use
different hypotheses. The counts are lower bounds, so their complements
are not achievable speedup estimates.

### Exact computation

The checker visits coordinates in increasing order. For each threshold
from 1 to 12, it includes a coordinate if all pair counts with earlier
included coordinates satisfy the threshold. Any such set suffices. It
keeps the best cardinality found through each threshold, since feasibility
persists at larger thresholds. Between the last computed threshold and
$n-1$, it uses that same cardinality as a lower bound. At $n$ it uses the
full set. Summing the resulting constant runs of the price differences
is exact. The checker uses rational arithmetic and one ceiling per block.

For a signed pair ratio, the code reduces the ratio of the 8-bit integer
significands, normalizes its magnitude into $[1,2)$, and stores the sign and adjusted
exponent difference. The numerator fits 9 bits, the denominator 8 bits,
and the biased exponent difference 9 bits. Equality is exact throughout.
The magnitude case uses two unsigned BF16 magnitudes. Sorting feature
rows or changing the global sign of a row leaves both counts unchanged.

## 5. Conditional extension to an actual path

This section explains how to apply the same counting proof to a single
execution with data-dependent routing. The new price is an explicit
deduction for the affected coordinates and for gates where label
propagation has not been established.

### Recovering a label at an arbitrary bounded input

Use the [branching model and domain](TRANSCRIPT_BOUNDS.md#7-a-bound-on-an-individual-execution-with-branching)
with a stronger numerical premise. In particular $|X_{ir}|\le2^{10}$,
$k\le2^{14}$, and $2^{-33}\le |W_{jr}|\le1$ for nonzero weights.
Require correctness at the current input and on mathematical probes
replacing one activation by $2^{80}$. This is a normal BF16 value.
The same prior state and coins are fixed for each comparison.

Assume finite native accumulators and absolute error per step at most
$2^{-20}(1+|s|+\sum_{\rm step}|p_r|)$, where $p_r$ are the exact products.
This is an explicit numerical hypothesis. The previous $2^{-14}$ condition
alone does not supply it. Fix an endpoint $e$ and take
$A=1+\sum_{r<e}|p_r|$ throughout the induction. The absolute error
$E_g$ after $g$ groups through this prefix satisfies

$$
2^{20}E_{g+1}\le(2^{20}+1)E_g+A,\qquad
1023E_g\le A\quad(g\le1024).
$$

The second inequality follows by induction on
$(2^{20}-g)E_g\le gA$, starting at zero. For the original accumulator
$S$, $|S|<2^{25}$. For the mathematical probe let $U$ be the new
accumulator and $T=2^{80}W_{jr}$ if the coordinate is in this prefix and
row. If the term is absent or zero, $|U-S|<2^{46}$. Otherwise
$|T|\ge2^{47}$, the sum of absolute values of all other products is at
most $2^{24}$, and

$$
|U-S-T|\le 2^{24}+(|T|+2^{24}+1)/1023+|S|<|T|/512 .
$$

Consequently $|U-S|>2^{46}$. Distinct possible signed terms are separated
by at least $|T|/256$ from $T$ because normal BF16 has eight significand
bits, including the leading one. The above strict margin recovers the
unique nearest term. Divide that term by $2^{80}$ to recover the exact
weight label. This reasoning uses numerical observations of the required
raw FP32 state. It never changes the served inference.

### Accounting for routing and unclassified subgraphs

For each row $i$, let $C_i$ cover activation coordinates that can affect
any executed control, address, predication or termination decision.
Include their data ancestors as in the first-different-decision argument
of the earlier note. Coordinates outside this set yield the same path
when individually changed. For every scalar on this fixed path assign
responses on the unmarked coordinates. At each endpoint use the recovered
labels just proved. At internal nodes any consistently assigned responses
satisfying the local laws suffice. Use a single response vector per scalar
across all endpoints and thresholds, including stopped gates.
The law on internal nodes is a separate
obligation from recovery of endpoint labels.

For each endpoint trace predecessors backwards only while their local
support and pair laws are established. Stop at an unclassified gate and
treat its output as an additional source. Let $F_{ijt}$ be the distinct
stopped gates for this endpoint. With $S_v$ denoting their response support
on unmarked coordinates, put

$$
D_{ijt}=|P_{jt}\cap C_i|+
\sum_{v\in F_{ijt}} \max\bigl(0,\,
|S_v\cap(\{i\}\times P_{jt})|-1\bigr).
$$

Assume actual sources have support at most one or are included in this cut.
Count only classified binary combinations. Then

$$
G\ \ge\ \sum_{i,t}\max\left(0,\,
\lceil L_t\rceil-\sum_j D_{ijt}\right).
$$

**Proof.** Remove marked coordinates from each selected subset. Each
removed coordinate costs at most one required union. In each endpoint's
restricted graph a stopped gate covering $v$ chosen coordinates could be
represented for the union proof by at most $\max(0,v-1)$ virtual binary
unions of singletons. Subtract these virtual nodes. Only the remaining
actual gates are priced. They still propagate labels to every reached
endpoint through a classified path. Count a gate once per feature with
such a path, regardless of the number of paths. The multiplicity proof
is unchanged. At each threshold the loss is bounded by the same integer
$\sum_j D_{ijt}$. The coefficients of the threshold sum, including $1/n$,
sum to one. Thus that integer suffices before or after ceiling.

This bound allows arbitrary sharing, program specialization, and cuts.
A large deduction can leave no positive conclusion. The tables in Section 4
use the fixed-graph hypotheses with no deductions. The weight files alone
provide no bound on the deductions on a remote device.

## 6. Relation to classical results and verification

* [Boyar and Find, §2](https://arxiv.org/pdf/1305.3041#page=3) study
  cancellation-free circuits using a support condition along every path.
  Our local law also tracks numerical labels, including signed ratios.
* [Find et al., Theorem 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC5432968/)
  give the classical rectangle bound for OR circuit wires. Each pair in our
  proof constrains all the features using one gate. We count binary
  combinations directly and allow a different multiplicity for every pair.
* [Charikar et al., Lemma 3](https://ii.uni.wroc.pl/~aje/WordEq2015/papers/Charikar.pdf#page=4)
  count the substrings introduced by concatenations. Section 3 specializes
  that counting idea to adjacent labeled positions and binary combinations.

The threshold and deduction arguments above are derived here. We do not
attribute these BF16 statements to those papers.

[Sharing.lean](Sharing.lean) proves the union count for overlapping
supports, the weighted counting and price identities, the ordered boundary
count and the distinct-label count. Its integer price lemma gives the
exact rational inequality by taking a scale divisible by every integer
from 1 to $n$. [ProbeLabels.lean](ProbeLabels.lean) proves error propagation
from the recurrence, the two separation inequalities, and uniqueness of
the nearest label using common dyadic integer units.

The proof from the numerical graph to the Lean hypotheses, the cut
deductions, and the link from the Python data to the formal quantities
are written arguments. Neither the local error bound nor label propagation
has been verified for every allowed GPU execution.

Run from the repository root with the [study dependencies](README.md#run-locally)
and the matching sample.

```sh
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/Sharing.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/ProbeLabels.lean
python -m pytest -q scripts/native_bf16
python scripts/native_bf16/sharing_bounds.py data/native.safetensors
```
