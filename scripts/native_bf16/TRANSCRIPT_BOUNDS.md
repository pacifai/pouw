# Arithmetic lower bounds for BF16 accumulator transcripts

**Result.** A fixed circuit of products and sums that locally preserve
zero patterns on binary inputs needs at least $mnk$ scalar multiplications,
even allowing unlimited separate preprocessing with monotone zero patterns.
For one model with arbitrary preprocessing, a different argument bounds
how many steps must combine activation values. It depends on how widely
intermediate results are shared. Section 7 extends this argument to
individual executions of programs with data-dependent control.

These are deterministic circuit bounds. Applying them to a particular run
requires evidence that its evaluator follows the corresponding restrictions.
The values of a transcript alone do not supply that evidence.

| What the evaluator can do | Additional condition | Lower bound |
|---|---|---|
| Share arbitrary intermediate results in the binary support model | Fixed graph for all operands, locally preserves zero patterns | $mnk$ scalar multiplications |
| Use signed arithmetic and arbitrary weight preprocessing | One graph for a family of $2^d$ distinguishable models, at most $B$ bits per gate across row cuts | $md/B$ scalar gates |
| Specialize the entire graph to one weight matrix | At most $a$ activation-dependent arguments per combining gate and at most $h$ final outputs downstream of each | $m\sum_j (d_j-1)_+ / ((a-1)h)$ combining gates |
| Specialize to one matrix, with any sharing and fan-in | Fixed scalar producers for the actual checkpoint values | $mD_b(W)$ scalar results |
| Select the executed graph using the inputs | Local error bound and per-run control and sharing counts | Section 7, discounted by the coordinates that can affect control |

The units differ. Do not add the rows, equate a gate with a GPU cycle, or
apply the table to a verifier that only checks a compact representation.
Proposition 4 uses every intermediate checkpoint. The [extension to shared
computations](SHARED_TRANSCRIPTS.md) also uses them to count binary
combinations without a cap on downstream uses. It gives bounds for the
two sample projections under separate magnitude and ratio conditions.
The [comparison proof](ORDER_BOUNDS.md) covers rounded monotone paths
with disjoint inputs at each combination, including a bound on an
individual execution. [Proposition 6](ARITHMETIC_RESULTS.md#an-individual-execution-without-monotone-arithmetic)
extends Proposition 4 to a single path with overlapping inputs.
The [overlapping-input proofs](OVERLAPPING_INPUTS.md) give stronger
counts under additional state or interface conditions.

## 1. Definition and hardware assumptions

Consider one projection with $X$ of shape $m\times k$ and stored weight rows
$W$ of shape $n\times k$, both BF16. The result has shape $m\times n$.
A row is one input vector. For repeated calls sharing $W$, use
$m=\sum_r m_r$ when the graph handles those rows as independent inputs.
No distributional independence is needed. This is a statement about the
domain on which the program is correct. End-to-end model inputs need not
range over all possible vectors at every layer.

Fix the hardware, kernel, instruction ordering, layouts and accumulator
format. Write $H_g$ for the actual FP32 accumulator transition on instruction
group $g$, with a separate initial overwrite. For the [Hopper study
kernel](hopper.cu), one such group consumes 16 entries of the reduction.
For each live pair $i,j$, set $s_0=+0$ and define

$$
s_{g+1}=H_g(s_g, X_{i,16g:16g+16},W_{j,16g:16g+16}).
$$

The complete transcript $T_b$ contains the 32 raw bits of each $s_{e/16}$
for $e=\min(tb,k)$ and $1\le t\le\lceil k/b\rceil$. Here $k$ is a
multiple of 64 and $b$ is 16, 32, 64, 128, 256 or 512. This includes the
last FP32 state before conversion to BF16. The kernel observes these states
in registers. It does not export an array of all of them.

This definition retains every intermediate rounding inside $H_g$.
[NVIDIA's PTX specification, §9.7.15.5.2](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#asynchronous-multiply-and-accumulate-instruction-wgmma-mma-async)
specifies at least single precision for accumulation and leaves the internal
order, rounding and subnormal handling unspecified. Modeling each instruction
as 16 sequential IEEE fused operations would require further evidence.
The [H100 measurements](HOPPER_RESULTS.md) established equality with the
plain custom kernel on the tested values. They also found bit differences
from vLLM. A production kernel with a different reduction needs its own
transition and checkpoint definition.

The first four propositions use two restrictions of the numerical function.

* **Binary support.** On binary inputs the numerical nonzero bit after a
  16-wide step is the OR of the prior bit and the 16 pairwise ANDs. Exact
  summation of these small nonnegative integers suffices. In the target
  shapes every prefix is at most 14,336.
* **Unit response.** An all-zero activation row gives numerical zero.
  For the unit vector $e_r$, a checkpoint at endpoint $e$ has value
  $W_{jr}$ if $r<e$ and zero otherwise, using zero-based input indices.
  Only one product can be nonzero, and its value is exactly representable
  in FP32 for finite normal BF16 weights. We assume this single term survives
  subsequent additions of zeros. Both signs of zero count as zero here.

These are explicit local hardware assumptions. They can be tested separately.
They place no accuracy tolerance on the transcript. Equality of raw bits
implies equality under each numerical observation. The proofs use the
restricted inputs only as mathematical tests of a program's required
function. They add no work, perturbation or second multiplication to inference.

## 2. What the lower bound quantifies

A scalar circuit is a finite directed acyclic graph. A gate takes earlier
values and produces one scalar. A straight-line program executes its gates
in a fixed order without value-dependent omissions. Unroll register reuse
and repeated calls. Count actual scalar operations in that graph. Copies,
serialization, transfers and output storage contribute zero. Count the
scalar components of vector instructions separately under the stated
decomposition. This does not assert that they take separate cycles.

The common inference in the proofs is

$$
\forall C\quad
\big[\forall z\in\mathcal D,\ C(z)=T_b(z)\big]
\ \Longrightarrow\ \mathrm{size}(C)\ge L
$$

within a specified class of graphs. If this graph executes in full,
the same size applies to **every** $z$ in its domain, even a deliberately
chosen one. The domain can have fixed weights in Sections 5 and 6.
Selecting a graph for a single request gives a different quantifier.
Availability of a correct output for that request does not establish
correctness on the larger domain or execution of the graph.

For a dispatcher with different graphs, one may prove a separate bound
for each allowed branch. Each proof needs its test inputs to be within
the domain of that branch, or a separate reason that the branch computes
the function on those inputs. A guaranteed lower bound takes the minimum
over eligible branches.

## 3. Full multiplication count by Boolean restriction

**Classical result.** [Paterson, Theorem 1, §5](https://wrap.warwick.ac.uk/id/eprint/46302/7/WRAP_Paterson_cs-rr-002.pdf#page=11)
proves that a binary AND/OR circuit computing the rectangular Boolean
matrix product needs at least $mnk$ AND gates and $mn(k-1)$ OR gates.
It allows shared intermediate gates. [Jukna, Lemma 7](https://arxiv.org/pdf/1406.3065#page=9)
uses a related transfer from arithmetic to Boolean support for semirings.
The argument below uses local gate laws because rounded arithmetic does
not in general satisfy the algebraic laws of a semiring.

**Proposition 1.** Fix one graph correct for all pairs of binary matrices
as well as the target BF16 inputs. Let $u(x)$ be the nonzero bit. On all
reachable values for binary inputs require

$$
u(\operatorname{product}(x,y))=u(x)\land u(y),\qquad
u(\operatorname{sum}(x,y))=u(x)\lor u(y).
$$

A fused operation may be charged as one of each when its support is
$(u(x)\land u(y))\lor u(z)$. An instruction with many lanes must admit
the corresponding expansion with the counted number of scalar products.
Each free wire's support must be a fixed source bit or a fixed Boolean
constant throughout the binary domain. These laws hold for positive sums and products in
range with no cancellation or loss of the last nonzero term. They are a
restriction on the evaluator on the whole binary subdomain.

Replace each gate by its Boolean counterpart. Induction in program order
preserves the support of every register. The hardware binary law and an
induction over the 16-wide groups identify the last output as

$$
u(s_{k/16})=\bigvee_{r=0}^{k-1}(X_{ir}\land W_{jr}).
$$

Applying Paterson's theorem to all output coordinates proves the claimed
product and addition counts. Fixed Boolean constants can be propagated
away. The proof never assumes that a particular pair of entries must be
multiplied directly.

### Separate preprocessing costs can be removed

Suppose preprocessing of $W$ is arbitrary in cost and emits a finite list
of scalar values. Their nonzero bits must be monotone functions of the
binary weight bits, meaning that changing any input bit from 0 to 1
cannot turn an output bit off. Every such Boolean function has a finite
AND/OR representation by listing its minimal true inputs. Let $P$ count
AND gates for the entire list. The online graph, including wiring, remains
the same for every $W$.

Take $R$ independent activation blocks with the same $W$. Use one copy
of the preprocessing and $R$ copies of the online circuit costing $c$
ANDs each. This computes a single Boolean product with $Rm$ rows, hence

$$
P+Rc\ge Rmnk.
$$

Taking $R=P+1$ excludes any integer $c<mnk$. This replication is a proof
device, independent of how many times a real model serves requests.
It also works on a whole unrolled session with independent input rows.
For separate preprocessing on both operands take $R$ row blocks and
$R$ output-feature blocks. Pairing all blocks gives
$R(P_X+P_W)+R^2c\ge R^2mnk$, with the same conclusion. Repeat the count
for ORs. Joint preprocessing of the particular pair lies outside this
argument.

## 4. Signed arithmetic with arbitrary weight preprocessing

We can drop the support laws on the evaluator and keep a quantitative
bound by limiting how many weight bits each gate can consume. The
counting step uses the deterministic one-way [Index problem, §4](https://theory.stanford.edu/~tim/w15/l/l2.pdf#page=6).

**Proposition 2.** A fixed graph handles one common family of at least
$2^d$ distinguishable weight matrices. The weight preprocessor can compute
any functions of $W$. For each activation row $i$, freeze every other row
to zero. Follow the gates reachable from row $i$ and leading to its final
outputs. List the incoming operands from outside this subgraph. Those
operands are independent of row $i$. A gate inside can also use the
activation and all its earlier results. Charge the bit widths of incoming
weight-dependent operands to their consuming gate. Count each such use
even if a register or cached value is shared. Model-dependent routing,
instructions and lookup results must be covered by this representation.
The cut locations and bit widths are fixed independently of the weights
and probe. Incoming word values can depend on the weights alone.

Let $b_{ig}$ be those bits at gate $g$ for row $i$. Assume
$\sum_i b_{ig}\le B$ for every gate, with $B>0$. All weight dependence
of a row's answers must enter through this cut. Then the number $G$ of
online scalar gates satisfies

$$
G\ge\left\lceil md/B\right\rceil.
$$

**Proof.** Each row's incoming bit string determines its output as a
function of the probe. Two matrices differing in entry $(j,r)$ give
different answers on $e_r$ in column $j$ by unit response. Thus all
$2^d$ labels need distinct strings for that row. This proves
$\sum_g b_{ig}\ge d$. Summing over rows and interchanging sums gives
$md\le\sum_g\sum_i b_{ig}\le GB$. No distribution on weights or
activations was used.

For a concrete alphabet choose either sign, all 128 BF16 fraction fields,
and 128 normal exponents from −64 through 63. There are $2^{15}$ choices
per entry, so $d=15kn$ for a graph supporting all such matrices. A graph
correct on all BF16 inputs also includes this family.

* For disjoint row computations where weights enter only as one 16-bit
  coefficient of each charged scalar product, $B=16$. This gives at least
  $15mnk/16$ scalar multiplications, even with signed intermediate values.
  Gates with zero incoming bit charges drop out of the sum. Their code
  can be inlined into later gates and the final readout for this count.
* If a scalar gate combines two 16-bit operands with a 32-bit accumulator
  and at least one operand depends on the row, at most 48 bits can come
  from outside that row's subgraph. If these are the widest gates and
  each contributes to at most one row cut, $B=48$ gives $15mnk/48$
  scalar **gates**. They need not all be multiplications.
* If one gate is charged by up to $h$ row cuts, each with at most $p$
  bits, use $B=hp$. Reusing a weight does not count as extra memory
  traffic. This is a bound on the input capacity of arithmetic operations.

For a checkable extension, suppose at most $s$ entries choose a specialized
graph, and fixing them leaves all remaining entries independently variable
in the stated alphabet. Apply the proof within each graph with
$d=15(kn-s)$. Merely bounding the number of graphs does not guarantee
that every graph serves a sufficiently large family.

## 5. A graph specialized to a single fixed matrix

The next two results allow the preprocessor to choose every gate, constant
and wire using the entire weight matrix. They require one fixed online
graph correct on all zero and unit activation probes. This is natural for
a dense projection kernel whose shape determines its schedule. The graph
may compute arbitrary signed functions. All nontrivial combinations of
activation values must be charged, including any value-dependent selection.

**Proposition 3.** Let $d_j$ be the number of nonzero weights of output
$j$. Suppose each charged combining gate reads at most $a\ge2$
activation-dependent scalars and reaches at most $h\ge1$ distinct final
scalar outputs. Count each final feature of each activation row separately.
Then the number of scalar combining gates satisfies

$$
G_{\rm combine}\ge
\left\lceil\frac{m\sum_j\max(d_j-1,0)}{(a-1)h}\right\rceil .
$$

**Proof.** Consider the graph of all ancestors of one final output, after
discarding weight-only inputs. Every nonzero weight forces a path from the
corresponding activation coordinate. Otherwise the graph would give the
same value on zero and the corresponding unit probe, contrary to unit
response. Let $D\ge d_j$ raw activation coordinates and $L$ gates appear
in this graph. Every vertex except the output has at least one outgoing
edge. Thus the number of edges is at least $D+L-1$. Summing incoming
activation degrees $r_g$ at gates counts all those edges. Hence
$\sum_g\max(r_g-1,0)\ge\max(d_j-1,0)$.
Contract unary operations and copies before counting. In the Lean
statement, each remaining gate outside a given ancestor graph gets a
dummy slot pointing to itself with zero excess degree. Summing the
inequality over all final outputs charges each combining gate at most
$(a-1)h$ times.

Sharing one raw input or one weight across features is free. The parameter
$h$ concerns **computed combinations** that feed several outputs. In
particular, one scalar multiply-add with a fixed weight, one activation
and one previous accumulator combines at most two activation-dependent
scalars. A tensor instruction requires a justified scalar decomposition
before using $a=2$. With a single 16-product accumulator step counted as
one gate, there can instead be 17 activation-dependent arguments.

## 6. A bound using every checkpoint

**Proposition 4.** For fixed $W$, form each weight row prefix ending at
$e=\min(tb,k)$ and fill later coordinates with zero. Keep those vectors
with at least two nonzero entries. Identify exact duplicates and identify
a vector with its global negation. Write $D_b(W)$ for the remaining
number of classes. Then a fixed graph that produces each checkpoint as
a scalar needs at least

$$
mD_b(W)
$$

online scalar producers. This permits unbounded sharing and fan-in, any
functions of individual raw activation inputs for free, and free copies
and sign reversals of intermediate values. Charge any further scalar
transformation. Values may be consumed immediately without being stored.

**Proof.** For a required scalar, collect its value on each global unit
probe minus its value on the all-zero input. Unit response gives exactly
the padded prefix on its row and zero on the other rows. A weight-only
constant has zero response. A function of one activation coordinate can
have support on only that coordinate. Each retained class therefore needs
a computed result. One gate can account for only one class up to sign.
Distinct rows use disjoint input coordinates, so their nonzero classes
are also distinct. The pigeonhole principle gives the bound.

The count compares functions across probes. It requires producing
the intermediate scalars. No output-write assumption enters the proof.

## 7. A bound on an individual execution with branching

We can replace the common-graph requirement of Proposition 3 by a
numerical assumption and an explicit accounting of control flow. This
lets the graph depend on both operands. We state all quantitative
conditions since the hardware manual alone does not certify them.

**Proposition 5.** Take any finite inputs in the following ranges, with
$k\le 2^{14}$ and $16$ dividing $k$.

* $|X_{ir}|\le 2^{10}$. Each weight is zero or has magnitude between
  $2^{-33}$ and 1.
* Fix all prior state, including any weight preprocessing, independently
  of the current activation. Require exact correctness on this input and
  on each input replacing just one activation coordinate by the BF16
  value $2^{64}$. These are mathematical comparisons inside the proof.
  They are never applied to served inputs.
* Require finite accumulator states on these tests. For the exact real
  products $p_r$ in one 16-wide step, assume the following local error
  bound on the target instruction, including any internal rounding.

$$
\left|H_g(s)-s-\sum_{r\ \mathrm{in\ step}}p_r\right|
\le 2^{-14}\left(1+|s|+\sum_{r\ \mathrm{in\ step}} |p_r|\right).
$$

This deliberately loose absolute error condition requires no relative
accuracy for a result near zero. It is a **hypothesis** about the target
arithmetic. It has no computational cost term. The constants provide a
separation proof using ordinary BF16 numbers and ample exponent range.

One independent sufficient condition illustrates its scale. Consider a
step formed by at most 32 rounded nodes in a tree that multiplies pairs
and adds their products and the prior accumulator. Suppose each local
error is at most $2^{-20}$ times one plus the absolute product, or one
plus the sum of absolute addends. Put $M=1+|s|+\sum |p_r|$ and let $F$
be the sum of absolute local errors. Each local scale is at most $M+F$
because the two summation subtrees are disjoint. Then
$F\le32\cdot2^{-20}(M+F)$, so $F\le M/32767 < M/16384$.
This is an example of a sufficient rounding model. The PTX specification
does not assert that particular tree or local error law.

Take a deterministic execution or fix random coins for which the same
correctness holds. Unroll the **actual** execution into its data graph.
For row $i$ mark in $C_i$ every activation coordinate in that row that
can reach an executed decision, by tracing its data predecessors. Include
all branches, addresses, routing, predication, variable loop counts,
early termination and result selection. Use immutable versions for
registers and memory. All activation-dependent state must be represented.
Allow fixed memory contents and preprocessing to be free.

Let $J_j=\{r: W_{jr}\ne0\}$. For the realized computation of all final
FP32 states, let $a$ and $h$ bound activation fan-in and downstream
output count as in Proposition 3. Then on this particular input

$$
(a-1)h\, G_{\rm combine}
\ \ge\ \sum_{i,j}\max\bigl(|J_j\setminus C_i|-1,0\bigr).
$$

**Numerical proof.** Put $A=1+\sum_r|p_r|$ for the entire dot product
and $E_g$ equal to the absolute error from the exact prefix at step $g$.
The previous computed magnitude is at most the sum of the preceding
absolute products plus $E_g$. The triangle inequality gives

$$
E_0=0,\qquad 16384 E_{g+1}\le 16385 E_g+A .
$$

Induction gives $(16384-g)E_g\le g A$. In particular $15 E_g\le A$
through all 1,024 possible steps. On the original row the sum of absolute
products is at most $2^{24}$, so the final magnitude is less than $2^{25}$.
On changing one supported coordinate, the new term has magnitude
$P=2^{64}|W_{jr}|\ge2^{31}$. All other terms together still have absolute
sum at most $2^{24}$. The final magnitude is at least

$$
P-2^{24}-(1+P+2^{24})/15 > 2^{25}.
$$

Thus each supported coordinate is individually necessary even when the
other inputs are held at their **actual** values. The argument concerns
the final FP32 state before the output conversion.

**Graph proof.** Changing one coordinate outside $C_i$ leaves the
executed decisions unchanged. If there were a first different decision,
its inputs would be computed along the same prefix of the execution,
with no data path from the changed coordinate. That would give the same
decision. On this common path a coordinate in $J_j\setminus C_i$ must
therefore have a data path to the output, since the numerical proof
forces the output to change. Apply the edge count of Proposition 3 with
$|J_j\setminus C_i|$ required inputs per output.

For a shape-only schedule all $C_i$ are empty. More generally if a
separate analysis bounds $|C_i|$ by $c_i$, one may replace the required
input count by $\max(d_j-c_i,0)$. A large dependence of control on inputs
can make the bound vacuous. The weight checks below establish only the
weight range and degrees. They do not certify the execution path, the
activation range or the local instruction error law.

### A weaker bound even with unrestricted sharing

A second count removes both $h$ and the need to know each $C_i$. Select
any set $U$ of final features. Include the data ancestors of all $m|U|$
selected results and **all** executed decisions and addresses in one
graph. Let $Q$ count the additional scalar roots needed for the latter.
For a decision reading several raw values, include each as a root or
charge its combining operation. Include every predecessor even when the
decision itself costs no arithmetic.

Put $d(U)=|\bigcup_{j\in U}J_j|$. For each of the $md(U)$ sensitive
activation coordinates there must be a path to a selected output or to
a decision root. The same first-divergence argument proves this claim.
With $L$ gates, at most $m|U|+Q$ vertices can lack an outgoing edge.
The edge count in Section 5, now on the union, gives

$$
(a-1)G_{\rm combine}+Q\ \ge\ m\bigl(d(U)-|U|\bigr).
$$

Here $G_{\rm combine}$ includes combinations in control computations.
It counts arithmetic alone if every combining operation is arithmetic.
For either sample matrix one dense feature suffices to give
$(a-1)G_{\rm combine}+Q\ge4095m$. For a purely arithmetic lower bound
subtract the decision allowance $Q$. Counting each gate once regardless
of sharing loses the factor proportional to the number of output features.
This quantifies exactly which part of this argument needs a sharing limit.

## 8. Numbers for the study

Examples from the [Llama 3.1 8B projection shapes](serving.py) per input
row. Each column is a separate lower bound under its own assumptions.

| Projection | $k$ | $n$ | Proposition 1 products | Proposition 2 products, $B=16$ | Proposition 2 gates, $B=48$ |
|---|---:|---:|---:|---:|---:|
| Query, key and value | 4,096 | 6,144 | 25,165,824 | 23,592,960 | 7,864,320 |
| Attention output | 4,096 | 4,096 | 16,777,216 | 15,728,640 | 5,242,880 |
| Gate and up | 4,096 | 28,672 | 117,440,512 | 110,100,480 | 36,700,160 |
| Down | 14,336 | 4,096 | 58,720,256 | 55,050,240 | 18,350,080 |
| Vocabulary head | 4,096 | 128,256 | 525,336,576 | 492,503,040 | 164,167,680 |

For a call with 16 rows these bounds scale by 16 under the same assumptions
on sharing. For example the first entry becomes 402,653,184 products.
Apply a fresh bound to each operation only if its input domain and
accounting justify it. In particular the table does not assert that all
rows of every internal model layer can vary independently.

### Fixed-weight certificates

The [checker](weight_profiles.py) read the BF16 sample used in the
[local study](README.md#run-locally), SHA-256
`a1ef3ede190084d14d5d96d90bea631fb5def9bfb922d4585f58359d9621789a`.
All 41,943,040 entries across the two matrices were normal and nonzero.
The smallest and largest magnitudes were approximately 1.946e−10 and
0.463 on the output projection, and 1.019e−9 and 0.316 on the combined
query, key and value projection. Both meet the weight range in Section 7.
Thus Proposition 3 gives the following counts of combining gates for
$a=2,h=1$, with Proposition 4 shown separately.

| Actual weight | Combining gates per row | $D_{16}$ | $D_{32}$ | $D_{64}$ | $D_{128}$ | $D_{256}$ | $D_{512}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Layer 0 output | 16,773,120 | 1,048,576 | 524,288 | 262,144 | 131,072 | 65,536 | 32,768 |
| Layer 20 query, key and value | 25,159,680 | 1,572,864 | 786,432 | 393,216 | 196,608 | 98,304 | 49,152 |

These are properties of the files and conditional counts derived from
them. No execution times or tensor-core utilization were measured here.
The checker rejects subnormals and nonfinite values, normalizes signed
zeros, and makes the first nonzero entry positive. It sorts full rows
by bytes so each equal-prefix class is contiguous. An extension with only
zeros adds no class. An extension with a nonzero in its new block differs
from every earlier padded prefix. This counts exact classes without relying
on hashing. Small tests compare to explicitly padded prefixes.

## 9. Evidence and open questions

| Evidence | Scope |
|---|---|
| [Support.lean](Support.lean) | Induction from the hardware step predicate to every prefix, support simulation for a register program, arithmetic removing preprocessing costs |
| [Capacity.lean](Capacity.lean) | Distinct-producer counting, bit packing and injectivity, per-row and aggregate bounds, graph edge counts and sharing |
| [Rounding.lean](Rounding.lean) | Error propagation from the scalar recurrence and the two strict separation inequalities after scaling all dyadic numbers to a common integer unit |
| Literature | Paterson's Boolean theorem is imported as a mathematical result in the written proof |
| Python checks | Actual weight properties and agreement with small exact enumeration |

The link from the local instruction error to the recurrence and the
first-different-decision argument are written proofs. Lean does not prove
a hardware model, lower GPU code to a circuit, check the Python certificate,
or formalize Paterson's theorem here. Matching a program to each formal
premise is a separate obligation.

**Open.** Can one prove a substantial bound for all admissible executions
when evaluation can specialize jointly to both operands? Can one retain
the [overlapping-input counts](OVERLAPPING_INPUTS.md) without a limit
on exposed state or a bound on additional inputs? Can
one transfer a scalar count to occupied GPU capacity with a sound cost
model? These results do not grant fresh-work credit. A bound on how many
gates a program contains gives no timestamp for when they ran.

### Reproduce

From the repository root, install the [study dependencies](README.md#run-locally)
and use its BF16 sample as `data/native.safetensors`. The Lean checks use
only the standard library. The [extension](SHARED_TRANSCRIPTS.md#6-relation-to-classical-results-and-verification)
and [comparison proof](ORDER_BOUNDS.md#6-verification) each have
two further Lean checks and use a separate weight checker.
The [overlapping-input study](OVERLAPPING_INPUTS.md#6-reproduce-the-counts)
adds two Lean files and an optional C++17 pair counter.
The [verifier randomness study](VERIFIER_RANDOMNESS.md#reproduce)
has two further Lean checks and independent numerical reference tests.
The [reversible accumulator study](REVERSIBLE_ACCUMULATORS.md#6-cpu-measurements-and-reproduction)
adds two Lean checks and a CPU experiment with the same BF16 sample.
The [history experiment](HISTORY_STATE.md#5-cpu-measurements-and-reproduction)
adds three Lean checks for representation, history comparisons and
checkpoint reads.
The [individual product study](INDIVIDUAL_PRODUCTS.md#reproduce)
adds two Lean checks and an exhaustive significand classification.

```sh
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/Support.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/Capacity.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/Rounding.lean
python -m pytest -q scripts/native_bf16
python scripts/native_bf16/weight_profiles.py data/native.safetensors
```
