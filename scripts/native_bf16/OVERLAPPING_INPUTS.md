# Lower bounds without disjoint inputs or monotone arithmetic

The two results here allow both children of a computation to depend on
the same activation. Intermediates can cancel. The weight matrix can be
selected arbitrarily within the numerical domain, preprocessed without a
cost limit, and used to choose the graph. The conditions on its entries
are deterministic tests. The test results can change when the weights do.

The strongest result here that needs **no order or neutrality property
of any operation** is the [32-bit state bound](STATE_CAPACITY.md) and its
extension to general computation graphs below. A second
[distance bound](METRIC_BOUNDS.md) only needs the unit-input behavior
of the native target. To turn the distance into an arithmetic count
it needs a separate, local property of the evaluator.

For both results the graph must run in full and be bit-exact on the
required domain. The probes are mathematical comparisons with the same
function. They add no operations to the actual inference. They assume
more than correctness on a single input or on the hidden states observed
in one run.

The [weight-only deduction cap](WEIGHT_ONLY.md) shows what remains of
the state bound without inspecting the graph. At interval 64 the two
samples retain about 1.56% of the reference addition count under the
fixed 32-bit model.

## 1. Results on the two model projections

Both Llama 3.1 8B matrices have $k=4096$ reduction terms. The layer 0
output projection has 4,096 features, and layer 20 combines 6,144 query,
key and value features. All 41,943,040 weights are nonzero and satisfy
the numerical range checks. The file SHA-256 is
`a1ef3ede190084d14d5d96d90bea631fb5def9bfb922d4585f58359d9621789a`.

The table compares two separate conditional bounds **per activation row**.
The denominator is $n(k-1)$, the 16,773,120 or 25,159,680 binary additions
in independent reductions. The table applies with zero interface deductions
as defined below. Its percentages describe neither multiply-add counts
nor elapsed time. No inferences about GPU utilization follow.

| Projection | Checkpoint interval | 32-bit state, binary combinations | Neutral regions, binary combinations |
|---|---:|---:|---:|
| Layer 0 output | 16 | 16,150,400 (96.29%) | 16,580,608 (98.85%) |
| Layer 0 output | 32 | 15,724,392 (93.75%) | 16,384,000 (97.68%) |
| Layer 0 output | 64 | 15,007,392 (89.47%) | 15,990,784 (95.34%) |
| Layer 20 query, key and value | 16 | 24,171,328 (96.07%) | 24,870,912 (98.85%) |
| Layer 20 query, key and value | 32 | 23,459,496 (93.24%) | 24,576,000 (97.68%) |
| Layer 20 query, key and value | 64 | 22,051,784 (87.65%) | 23,986,176 (95.34%) |

All six cases were evaluated twice, including the sets of counts used
at each checkpoint. The two runs agreed exactly. The two columns have
different premises and cannot be added.

## 2. The state argument in brief

Consider two checkpoints. Suppose each could be computed from one common
32-bit state and relatively few additional activation coordinates.
Under the [coefficient and numerical conditions](STATE_CAPACITY.md#2-checkable-conditions-and-lower-bound),
the proof exhibits a finite domain of BF16 inputs on which that state
would need to distinguish more than $2^{32}$ possibilities.

* For different features at one endpoint, or for different activation
  rows, four carefully chosen activation coordinates yield 4,886,080,128
  distinguishable pairs of numerical outputs. All other inputs visible
  to the two readouts stay fixed.
* For different endpoints in one row, 4,560,644,608 possibilities remain
  distinguishable. The later response identifies the new coordinate.
  With that coordinate fixed, the earlier response identifies the older
  pair. This allows the earlier computation to read the new coordinate.

Both counts exceed 4,294,967,296. The comparison allows arbitrary functions
of the common state and the permitted extra inputs. In particular, there
is no assumption about signs or whether the arithmetic preserves ratios.

The [numerical proof](STATE_CAPACITY.md#3-common-numerical-estimates)
retains the native 16-wide accumulator transition. It assumes exact
preservation of numerical values through groups of zero activations and
an explicit local absolute error bound with coefficient $2^{-20}$ on
the remaining groups. Both hypotheses require independent justification
for the chosen kernel.

## 3. Extension to arbitrary scalar computation graphs

The separation argument can be used even if a gate combines two
previously computed partial sums. Its conclusion then depends on the
number of additional coordinates available through the other inputs.

Use a fixed acyclic scalar computation graph under the same
[correctness and probe hypotheses](STATE_CAPACITY.md#1-evaluator-and-target).
A source depends on at most one raw activation. The condition on one
prior state plus one raw input is replaced by the following construction.

* Partition operations into regions with one exposed result each. Expose
  all required checkpoint values and all values needed by another region.
  Use an acyclic graph of regions. A single scalar gate is always an
  available region. Count each binary arithmetic combination exactly
  once, and write $a_g$ for the count in region $g$. Allow free copies and
  unary functions. A higher-arity instruction requires a justified
  decomposition to count binary operations.
* Each exposed result contains at most 32 bits of observable state. A
  region can use larger internal storage if it does not escape the region.
  Count any side information, control state or memory visible downstream
  as an additional input. No unrecorded state may carry information.
* Choose one earlier exposed scalar or source as the primary input $p(g)$.
  Let $U_g$ be any fixed set of raw activation coordinates which, together
  with $p(g)$, determines $g$ throughout the correctness domain. For
  instance, take the union of all raw ancestors of the other inputs.
  At a root one may use a raw input or a dummy constant as primary.
  Free unary readouts must depend on a single exposed value.
  Write $u_g=|U_g|$. There is no disjointness requirement on these sets
  or on their intersections with the primary input's ancestors.

Use the feature sets $J_t$ and integers $h_t\le b$ certified by the
[state theorem](STATE_CAPACITY.md#2-checkable-conditions-and-lower-bound).
Define $K=m\sum_t |J_t|h_t$. Then

$$
\sum_g \min(b,u_g)\ \ge\ K,\qquad
G=\sum_g a_g\ \ge\
\left(K-\sum_g \bigl(\min(b,u_g)-a_g\bigr)_+\right)_+ .
$$

Here $x_+=\max(x,0)$. The first inequality counts coordinates. The second
is an arithmetic bound, with a deduction that depends on the evaluator.

### Proof

For each selected row, feature and endpoint, start at its result and
follow primary inputs backwards, including the first region where the
running sum of $u_g$ reaches $h_t$. This point must exist. Otherwise a
source and fewer than $h_t$ raw coordinates would determine the required
output. Unit response forces dependence on at least $2b$ coordinates
and $1+(h_t-1)<2b$.

For any included $g$, the part **strictly after** it has total
additional coordinate count at most $h_t-1$. Composing the region
functions shows that the endpoint is determined by $g$ and at most that
many raw coordinates. This continues to hold if the other inputs share
ancestors or depend on $g$ themselves. If two selected outputs included
the same region, its 32-bit result would be a common state in one of
the two impossible cases of Section 2. Thus the selected segments
are disjoint as sets of regions. This conclusion uses no disjointness
of the inputs to a gate.

Capping each contribution at $b$ leaves the segment sum at least $h_t$.
Sum over the disjoint segments to prove the first inequality. The second
follows from $\min(b,u_g)\le a_g+(\min(b,u_g)-a_g)_+$.

When the graph is known, one can deduct only the excess on the chosen
segments. For the stopping region use the exact remaining demand
$h_t$ minus the strict suffix sum, and for every other visited region
use $u_g$. Each of these charges is at most $\min(b,u_g)$ and the
charges sum to $K$. Deduct the positive excess over $a_g$ only for
these charges.

### When the deduction vanishes

Suppose each region consists of $a_g$ binary combinations and any number
of unary operations, all feeding the region's result. The region has at
most $a_g+1$ external activation-dependent input slots. Indeed a region
with $a_g$ binary and $v$ unary operations has at most $2a_g+v$ incoming
slots and at least $a_g+v-1$ internal edges. After choosing the primary
slot at most $a_g$ other slots remain.

If each other slot is a function of a single raw activation, then
$u_g\le a_g$. The whole state bound applies even to a balanced reduction
or a graph with internal reuse and cancellation. There may be unlimited
reuse of the primary state. The same full count holds whenever the other
slots together depend on at most $a_g$ raw coordinates. Arbitrariness of
the region's numerical function is important here.

More generally, if the union has size at most $c a_g$ for every region,
with $c\ge1$, then $G\ge\lceil K/c\rceil$. A bound on $c$ can be proved
from wiring alone by counting raw ancestors. For a program with
unrestricted sharing the whole-graph deduction can exhaust this result.
The [selected-segment cap](WEIGHT_ONLY.md#1-cap-on-the-deduction)
still guarantees one binary combination per selected checkpoint.
The [distinct scalar bound](ARITHMETIC_RESULTS.md#an-individual-execution-without-monotone-arithmetic)
remains a separate conclusion under its own assumptions.

## 4. The alternative distance result

The [distance proof](METRIC_BOUNDS.md) allows scalar states of arbitrary
precision with finite numerical values on the probes. One counts the
number of coordinates where two unit-input response vectors differ,
identifying vectors that differ by a global sign. Terminal separation
forces total distance in a forest of selected dependencies.

For both samples the first sufficient endpoint is $4b$. The certified
distance per row is $n(k-3b)$. If a region transmits its primary
response up to a fixed sign whenever its other inputs stay at baseline,
and each other input can change on at most one unit probe, each binary
combination pays for at most one unit of distance in aggregate. These are
local restrictions on the interfaces. All overlapping input dependencies
and arbitrary cancellation inside the regions are permitted. Section 4
of the distance proof gives deductions for the general case.

## 5. What holds for an adversarial choice?

The tests use exact integers on a supplied matrix. They can be required
as deterministic conditions on model weights, including weights selected
by another party. The resulting numbers are specific to the matrix.
For a dense matrix even a singleton feature set is admissible in the
state theorem from endpoint $2b$ onward. There is also a simple
weight-independent baseline for every dense matrix in the fixed
binary graph model. One final feature on each activation row requires
all $mk$ input coordinates by unit response. In the union of their
ancestor graphs, contract unary operations. With $G$ binary nodes at
most $m$ of the $mk+G$ vertices can lack an outgoing edge, so
$2G\ge mk+G-m$. This gives $G\ge m(k-1)$ even with unrestricted
sharing. The statement requires no state limit. It lacks the factor
of $n$ in the reference count. A coefficient test yielding large sets
and an independent interface bound give the stronger conclusion above.
The tests make no average-case or random weight assumption.

A model declaration can establish properties of the weights. By itself
it cannot establish the graph, its state sizes, the probe domain or its
interface deductions. A fixed graph correct on the probe domain incurs
the same operation count on a deliberately chosen request. A party
allowed to specialize the whole program jointly to that one input
pair is outside that quantifier. We have no uniform dense-work
guarantee for that setting, nor a conversion to GPU capacity.

The arguments apply to arbitrary preprocessing of the fixed model.
Several calls can be treated jointly when the combined program has the
joint probe domain. For separate calls the previous state must be fixed
independently of the activation varied in each proof. No inference bits
are changed and no extra evaluation is added to the serving path.

## 6. Reproduce the counts

The [Python checker](prefix_bounds.py) calls a [C++17 counter](pair_counts.cpp)
for all unordered pairs of weight rows. It checks both directions of the
coefficient inequality. The upper median of the nonzero magnitudes in a
row determines an exponent shift between zero and six that moves the
median into $[2^{-4},2^{-3})$ when possible. The same shifts are used
for all pairs. Doubling a positive normal BF16 value in this range adds
128 to its magnitude word. All scaled comparisons are exact.

For each endpoint from $2b$ onward the checker tries $h$ in
$\{8,16,32,64\}$ up to $b$. It joins two features by an edge when
they fail the required coefficient counts for this $h$. It visits the
features in increasing degree order, breaking ties by the row index,
and includes each feature compatible with all earlier selections. This
constructs a valid independent set. It retains the largest observed
product of set size and $h$. One feature with $h=b$ is always available
on the dense inputs. The result is a lower bound with no optimality
claim. The separate metric check uses all pairs of unscaled magnitudes.

Use the [study dependencies and matching sample](README.md#run-locally)
and run from the repository root.

```sh
mkdir -p runs
c++ -std=c++17 -O3 -pthread scripts/native_bf16/pair_counts.cpp -o runs/pair_counts
python scripts/native_bf16/prefix_bounds.py data/native.safetensors
python -m pytest -q scripts/native_bf16
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/StateCapacity.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/Metric.lean
```

The [tests](test_prefix_bounds.py) compare the compiled counter with
direct numerical counts on small fixtures and check the numerical
margins with rational arithmetic. [StateCapacity.lean](StateCapacity.lean)
checks the margin inequalities, finite-state counting contradictions
and disjoint tail count. [Metric.lean](Metric.lean) checks the arithmetic
of the tree bound and aggregation. The maps from an evaluator to the
formal hypotheses, the numerical input constructions, the general
region extension and the link to the weight checker remain written
proofs. No claim about execution of a particular GPU follows from
these tests.
