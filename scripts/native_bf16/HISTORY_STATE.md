# A wider BF16 accumulator with feedback from earlier checkpoints

**Result.** A second 32-bit word per output entry can preserve information
about earlier states and change later arithmetic while the decoded
inference stays exact in a bounded CPU reference. We prove a lower bound
on reading an existing trace under explicit access conditions. The
construction warrants **zero fresh inference credit** under the
[provider model](VERIFIER_RANDOMNESS.md#1-the-claim-we-want).

The distinction is between two questions. Can we tell that two numerical
histories differ? Can we tell when the underlying arithmetic ran? The
experiment addresses the first. The second requires a link to fresh
execution that is absent here.

## 1. One pass with feedback

Use the [bounded reference arithmetic](REVERSIBLE_ACCUMULATORS.md#3-a-single-pass-with-reversible-changes-of-scale).
Inputs are BF16 zeros or have absolute value in $[2^{-33},2^{10}]$.
The width $k$ is a positive multiple of 16 up to 16,384. Products are
accumulated in order with FP32 rounding to nearest, ties to even.
Write $T=k/16$ and let $S_t$ be the clean FP32 state after group $t$.

For each output entry keep a live FP32 value $Z$ and an integer history
word $h$. Keep a scale $q$ per row. Start all three at zero. The
challenge supplies a base shift per row and group, and a nonzero field
coefficient $r_t$ per group. Use $p=2^{31}-1$.

1. Enumerate the 64 shifts $-32,\ldots,-1,1,\ldots,32$ in that order.
   Add the sum of the preceding history words in the row to the base
   shift's index, modulo 64. Use the resulting shift $q_t$ for this row.
2. Multiply the incoming live state by $2^{q_t-q_{t-1}}$ and the next
   BF16 activation block by $2^{q_t}$. Accumulate the block using the
   original weights. This yields $Z_t=2^{q_t} S_t$.
3. At each output entry, update
   $h_t=(h_{t-1}+r_t U(S_t))\bmod p$. Compute $U$ from the bits of
   $Z_t$ and $q_t$ directly. The new words affect the next group.

Undo the last scale before the BF16 conversion. The bound on normal
exponents in the preceding study holds for **every** schedule. Induction
therefore proves exact recovery even when the schedule depends on the
whole history. No independence of $q_t$ and the inputs is needed.

The [CPU implementation](history_state.py) evaluates each of the $mnk$
scalar products once and holds no full trace. The additional persistent
history is $4mn$ bytes plus the row scales. Each group adds integer work
per output entry and a reduction across each row. A tiled GPU kernel
would have to address the synchronization across columns. No throughput
claim follows from the product count.

### What the history word represents

Use the clean FP32 magnitude bits $m$ and sign bit $s$ separately. The
nonzero clean magnitude lies in $[2^{-80},2^{35})$, so the biased
exponent is 47 through 161. Encode the two signs of zero by $s$. For
nonzero values use

$$
U=2(m-47\cdot2^{23}+1)+s.
$$

The live nonzero magnitude bits equal $m+q_t 2^{23}$, so the formula
works on the live state after adjusting the exponent offset. The largest
code is $2\cdot115\cdot2^{23}+1<p$. The code is injective on the domain
and a signed 64-bit temporary suffices before the modular reduction.

### Two histories that meet

Consider two runs of a scalar result with three groups. Each group has
one designated coordinate with weight one. Use the same base shift $-32$
in every group and coefficients $(128,128,128)$. The runs have contributions
$(1,1,1)$ and $(2,0,1)$.

| Run | Native checkpoints | History after group two | Group three shift | Final live value | Decoded BF16 |
|---|---|---:|---:|---:|---:|
| A | 1, 2, 3 | 673 | 2 | 12 | 3 |
| B | 2, 2, 3 | 674 | 3 | 24 | 3 |

By the second boundary the clean values agree. The remaining group is
identical. The past still changes the live multiplication. This is an
example of two codes for the same numerical value under common coins
and parameters, outside the one-code-per-state restriction.

## 2. What the history distinguishes

For two different **fixed** clean checkpoint arrays, choose independent
uniform $r_t$ from the nonzero field elements after fixing both arrays.
Then

$$
\Pr[\text{the two final history matrices agree}]\le 1/(p-1).
$$

Pick an output entry and a group $j$ where the clean words differ. Fix
every coefficient except $r_j$. Equality at this entry requires one
linear equation in $r_j$ with nonzero slope by injectivity of $U$.
There is at most one solution. When only that checkpoint differs,
equality is impossible for every allowed coefficient. Sharing the
coefficients across entries is fine for this argument. It gives no
independence across entries.

This is the [dot-product method for universal hashing](https://www.cs.cmu.edu/~15451-f24/lectures/lecture04-hashing.pdf#page=8)
with zero excluded from the coefficients. The clean arrays are independent
of the scales by §1. The probability bound concerns comparisons fixed
before sampling. It is neither an adaptive soundness error nor an
authentication guarantee. There is no deployed proof protocol here.

[HistoryTag.lean](HistoryTag.lean) checks the numerical coding bounds,
injectivity and the two separation lemmas under explicit field identities.
The prime check uses exact trial division in the tests. The sampling
argument above is separate.

## 3. A conditional lower bound for every trace

Give an evaluator the challenge, common public data and access to one
checkpoint word at a time. Allow adaptive queries and arbitrary local
arithmetic. Suppose that for a fixed trace there are $N$ distinct
coordinates each having an admitted alternative trace that differs at
that coordinate only. The common public data and initial information
available to the evaluator must be identical on the two traces. Draw all
coins from the same trace-independent distribution in both cases. Require
the entire final history matrix to be correct with probability at least
$1-\varepsilon$ on each trace separately.

Let $Q$ count distinct listed coordinates read on the original trace.
For any integer $d>0$,

$$
\mathbb E Q\ge N(1-2\varepsilon),\qquad
\Pr[Q\le N-d]\le\varepsilon+N\varepsilon/d.
$$

In particular an exact evaluator has to read all $N$ coordinates.
This uses [decision-tree sensitivity](https://www.math.toronto.edu/swastik/courses/rutgers/topics-S20/lec3.pdf)
with a distribution over the verifier and evaluator coins.

**Proof.** Fix all coins and a coordinate. If the original evaluation
does not read it, both evaluations see identical answers and return the
same result. The required results differ by §2. At least one evaluation
therefore errs. Each has error probability at most $\varepsilon$.
Summing the read probabilities proves the expectation bound. For the
second bound, pay once for an error on the original trace. On a correct
original evaluation every missed coordinate requires an error on its
alternative. The expected count of such errors is at most
$N\varepsilon$. Divide by $d$.

[HistoryAccess.lean](HistoryAccess.lean) proves the finite counting
statements including a possible agreement budget, zero here. The premise
about unread coordinates is the essential access assumption. If the
evaluator is given the activations or has prior information distinguishing
the traces, it need not hold.

### A family with fixed dense BF16 weights

The coordinate hypothesis can be realized numerically. Fix $n=16$ and
repeat the same $16$ by $16$ Hadamard matrix $B$ as the weight block
in every group. Its entries are signs and $BB^\top=16I$. For every
activation row choose an arbitrary binary vector $v_t$ of length 16
at each internal boundary. Set $v_0=v_T=0$ and choose the row block

$$
X_t=(v_t-v_{t-1})B/16.
$$

Then $X_t B^\top=v_t-v_{t-1}$. All activation entries are BF16 multiples
of $1/16$ of magnitude at most one. Every intermediate sum is a multiple
of $1/16$ of magnitude at most 17 and is exact in FP32. Thus $S_t=v_t$.
For every member of this family the weights, shapes and final outputs
are identical. Each of the $N=16m(T-1)$ internal coordinates can vary
independently. The tests check every one of 128 single-coordinate changes
for two rows and five groups.

These are genuine BF16 traces. The read bound applies when the evaluator
only learns about the particular trace through checkpoint queries. A
normal inference provider knows the operands. The theorem supplies no
conversion from these reads to executed scalar products.

## 4. Why the work guarantee remains open

There is a general restriction on feedback of this form. Fix the random
tape. Let $a$ be arbitrary auxiliary state, including the current scale,
history and position. Let $E(s,a)$ be the entire live representation.
Suppose the live step $K$ on an input block $u$ and the native step $H$
satisfy the first identity at every boundary including the final one,
and the second on every reached transition.

$$
D(E(s,a))=s,\qquad
K(E(s,a),u)=E(H(s,u),F(a,H(s,u))).
$$

Here $F$ can be any function of the old auxiliary state and the new
native checkpoint. Under these hypotheses the entire sequence of live
checkpoints is determined by the initial state, coins and native checkpoint
sequence. Indeed, induction gives $a_t=F(a_{t-1},S_t)$ and live state
$E(S_t,a_t)$ at every boundary. Equality of native **final states**
alone is insufficient, as §1 shows. Equality of native **traces**
suffices even with unbounded auxiliary width, nonlinear feedback and
different input lists satisfying the same local law.

[HistoryLift.lean](HistoryLift.lean) proves this implication, exact
decoding of all checkpoints and equality of all deterministic
observations of the live trace. For §1 the shift and history recurrence
give the required $F$ and the scale identity gives the local equation.

Apply the [equal-view condition](VERIFIER_RANDOMNESS.md#2-a-necessary-separation-condition)
to a statement fixed before the challenge. In this model the prior state
can already contain the complete native trace. Assume that the verifier
observes only the statement, coins and evidence derived from the live
trace, with no independent execution observation. In §1, given the native
trace, the auxiliary updates and encoding require no additional BF16
inference products. The same rule applies for every tape. Thus the two
histories can supply identical numerical evidence, one with fresh product
work and the other with none in the accounting window.

Fix any positive award threshold. If the honest miss probability is at
most $\alpha$ and the probability of awarding more than the actual work is
at most $\delta$, equal views require $\alpha+\delta\ge1$ in this model.
The read bound in §3 does not resolve this problem. Reading a checkpoint
and executing the products that created it are distinct accounting events.

**Design consequence.** Increasing the history size or changing the
feedback function alone cannot supply the missing execution observation
when the same premises hold. To justify a new candidate, specify what
fresh product-dependent information it requires beyond the fixed native
trace, and prove a cost for producing that information on every admitted
request. For an arbitrary $F$, the functional identity by itself makes
no efficiency claim. The inference-work conclusion needs the prior-state
and cost premises above. This leaves other one-pass designs open.

The [individual product study](INDIVIDUAL_PRODUCTS.md) places the
challenge inside the BF16 significand multiplication and compares
correction before and after accumulation.

## 5. CPU measurements and reproduction

The comparison harness runs two separate passes, one plain and one with
feedback. It checks every decoded FP32 word and final BF16 word bitwise.
It also checks each intermediate history word using the sign, exponent
and fraction of the plain state. The feedback count compares the actual
row shift to that group's base shift, excluding the first group where
no earlier history exists.

| Product | Rows | Changed shifts / later row groups | FP32 checkpoints | BF16 outputs |
|---|---|---:|---:|---:|
| Layer 0 output | 1, 16, 24, 128 | 42,408 / 43,095 | 177,209,344 | 692,224 |
| Layer 20 query, key and value | 1, 16, 24, 128 | 42,437 / 43,095 | 265,814,016 | 1,038,336 |
| Synthetic query times key | 1, 128 | 890 / 903 | 8,454,144 | 1,056,768 |
| Synthetic probability times value | 1, 128 | 64,896 / 65,919 | 8,454,144 | 16,512 |
| **Total** | **12 cases** | **150,631 / 153,012** | **459,931,648** | **2,803,840** |

In every case there were zero decoded FP32, history or BF16 mismatches.
Feedback changed 98.44% of the later row shifts. Two runs gave identical
reports. The [fixtures](study.py) use two Llama 3.1 8B projection
weight matrices with generated activations and isolated synthetic
attention products. Seeds 815 and 816 reproduce the schedules and
coefficients for testing.

This comparison is against the sequential reference only. Its clean
outputs already [differ from CPU linear on 722 elements](REVERSIBLE_ACCUMULATORS.md#6-cpu-measurements-and-reproduction)
in these cases. The experiment does not measure a native H100 kernel,
GPU overhead, fused attention or end-to-end model inference.

Use the [study environment and sample](README.md#run-locally) from the
repository root.

```sh
python -m pytest -q scripts/native_bf16
python scripts/native_bf16/history_state.py data/native.safetensors
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/HistoryLift.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/HistoryTag.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/HistoryAccess.lean
```
