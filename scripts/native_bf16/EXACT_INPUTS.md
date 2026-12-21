# Exactness of separately encoded BF16 operands

**Result.** On a bounded BF16 domain, two separate encoders that keep
the same shapes and domains and preserve every native output directly
can only permute reduction coordinates with matching signs. The
encoders need not be linear. This is a necessary condition on numerical
correctness, with no claim about computational hardness.

The statement is relevant when a verifier chooses a parameter before
the multiplication. Fix the parameter and all other encoder coins.
The **same pair of functions** must be correct for every operand pair
in the specified domain. The conclusion can be applied separately to
each such setting of the coins.

## 1. Hypotheses

Use $m,n,k>0$ and the matrix product with output at $(i,j)$ equal to
the native dot of activation row $X_i$ and weight row $W_j$. Write
$H(x,w)$ for that deterministic dot, with the chosen final BF16
conversion. A kernel returning an FP32 dot directly can use the same
argument if it satisfies the observations below. There is no bias,
correction or nonlinear output layer in this definition.

For a concrete domain take $\lambda=2^{-33}$ and

$$
D=\{0\}\ \cup\
\{v\in\mathrm{BF16}:\lambda\le |v|\le1\}.
$$

Use numerical values with one canonical zero. There are 8,451 values.
Both matrices can range over their entire boxes of entries in $D$.
Require $F$ to map the activation box to itself and $G$ the weight
box to itself. Each can mix all rows of its own operand. They use
the same public parameter but neither takes the other operand as input.
Require for every $X,W,i,j$

$$
H(F(X)_i,G(W)_j)=H(X_i,W_j).
$$

This is only numerical equality, a consequence of the requested bit
equality. If encoders distinguish the two zero encodings, the numerical
argument needs well-defined maps on the numerical boxes, for example by
canonicalizing zeros. The proof does not establish signed-zero behavior.

Assume only the following sparse observations of the native dot. Here
$e_r$ is a positive unit vector.

* A zero left row returns numerical zero. A signed unit on either side
  selects the corresponding entry on the other side, with the given sign.
* $H(a,\lambda e_s)=\lambda a_s$ for $a\in D^k$.
* If $a$ has two entries equal to $1$ or $-1$, the right operand
  matching those two signs and zero elsewhere gives exactly $2$.

The second observation is plausible because multiplication by this
power of two is exact on the box. The smallest nonzero product is
$2^{-66}$, well inside the normal range of BF16 and FP32. All other
products in that test are zero. We retain the observations as explicit
hypotheses on the kernel. We assume no associativity, distributivity or
linearity of its general rounded dot.

## 2. Proof of the necessary form

**Theorem.** There are a permutation $\pi$ of the $k$ coordinates and
signs $\sigma_r\in\{-1,1\}$ such that for all inputs and rows

$$
F(X)_{i,\pi(r)}=\sigma_r X_{ir},\qquad
G(W)_{j,\pi(r)}=\sigma_r W_{jr}.
$$

**Step 1. Every encoded weight row is available.** Suppose two weight
matrices have the same encoded value. Put $e_r$ in an activation row
and compare all output features. The original weights must agree in
column $r$. This works for every $r$, so $G$ is injective. It is a
self-map of a finite set and hence also surjective. This step requires
the full weight domain and the same encoders across that domain.

**Step 2. An encoded unit row has exactly one nonzero coordinate.**
Fix an activation matrix with first row $e_r$ and other rows zero.
Let $a$ be the first row after encoding. As the encoded weight matrix
ranges over its box, every $z\in D^k$ occurs in any given row. Thus
$H(a,z)$ must always lie in $D$, since it equals the original weight
entry in column $r$. Some choice of $z$ must give $1$.

Testing $z=e_s$ gives $a_s\in D$. Now test $z=\lambda e_s$.
A nonzero $a_s$ of magnitude below $1$ would make the product nonzero
with magnitude below $\lambda$, outside $D$. Every nonzero entry is
therefore a sign. Two such entries would imply an output of $2$,
also outside $D$. The zero row cannot produce $1$. Consequently
$a=\sigma_r e_{\pi(r)}$.

**Step 3. Both maps have the same signed permutation.** Step 2 gives
$\sigma_r G(W)_{j,\pi(r)}=W_{jr}$ for every $W,j$. Two different
$r$ cannot use the same position, since the original entries can vary
independently. Thus $\pi$ is a permutation and the displayed identity
specifies the whole weight map. Taking an original weight row equal to
$e_r$ now recovers the activation formula for every $X,i$.

The proof extends to an activation domain larger than $D$ when it
contains the indicated unit probes, the encoded activations remain
in that domain, and the stated unit observations hold there. The
first test of Step 2 forces the particular row $a$ into $D^k$ before
the multiplication by $\lambda$ is used. One cannot automatically
extend the **weight** domain this way.

## 3. What rounding adds

If agreement of all intermediate checkpoints is required, the pair
$e_r,e_r$ already forces $\pi$ to preserve membership on either side
of every checkpoint boundary, assuming a single surviving unit term.

A further result applies even when **only the final value** has to
agree. Suppose the reduction is grouped into equal groups of $w$
coordinates with no padding. Assume a separate observation about the
target. With only three nonzero products in three distinct groups,
take the products to be $+1,-1,\varepsilon$ where
$\varepsilon=2^{-30}$. The returned value must distinguish the case
where $\varepsilon$ is last from both other cases. Require this for
all relevant placements and sign factorizations, with the other
coordinates zero.

For example, this observation holds for a reference calculation with
each nonzero product added to the FP32 state under round-to-nearest,
ties-to-even, and zero groups preserving it. If the two unit terms
cancel first, the result is $\varepsilon$. Otherwise the addition
of the small term to either sign of one rounds to that sign of one,
leaving zero after cancellation. Both results survive conversion to
BF16. This is an example of the premise. The
[PTX specification](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#asynchronous-multiply-and-accumulate-instruction-wgmma-mma-async)
leaves aspects of accumulation order and rounding unspecified.
The CPU reference does not establish this property on Hopper.

**Corollary.** Under this additional observation, the permutation
preserves every group from the third onward and the union of the
first two groups. This concerns group membership. It leaves open
the order of coordinates inside groups.

**Proof.** Put a vertex for each original group on the left and
each destination group on the right. Each coordinate gives an edge
from its source group to its destination group under $\pi$. Parallel
edges are allowed. Every vertex has degree $w$.

Decompose the edges into perfect matchings. For any left-side subset
$S$, its $w|S|$ incident edges reach at least $|S|$ right-side
vertices because their degree is $w$. Hall's theorem therefore gives
a perfect matching. Remove it and repeat on the remaining regular
graph. See the [ETH graph theory notes, Corollary 5.9 and Theorem 8.16](https://www2.math.ethz.ch/education/bachelor/lectures/fs2016/math/graph_theory/graph_theory_notes.pdf#page=50).

Each matching picks one coordinate from each source group and gives
a permutation $p$ of groups. Consider any three distinct groups.
Their chosen coordinates land in three distinct destination groups.
Put $\varepsilon$ in the last source group of this triple and the
opposite units in the others. The simultaneous signs in the main
theorem preserve the three products. By the extra observation the
last member must remain last.

Number the groups from zero. For $j\ge2$ and any $i<j$, a third
index below $j$ different from $i$ exists. Therefore $p(i)<p(j)$.
At least $j$ images are below $p(j)$, and all $d-1-j$ later images
are above it for $d$ groups. This forces $p(j)=j$. The argument
holds for every matching, hence for every coordinate.

For $w=16$ the result preserves every prefix boundary at a multiple
of 16 from 32 onward. It gives no guarantee of exact FP32 accumulator
bits from final BF16 equality. If the final **FP32** values must agree
and zero groups leave prior values unchanged, truncation after a
preserved boundary also gives numerical prefix equality. Indeed the
signed permutation commutes with zeroing all later coordinates, and
the padded suffix then does not change the result. This last statement
requires a domain closed under truncation and causal group transitions.

## 4. Scope and verification

The main theorem needs correctness for all matrices in its boxes for
each fixed parameter. A jointly computed transformation, a weight-specific
activation map, a parameter restricting which matrix pairs are legal,
a changed representation or value range, or an output correction
falls outside this theorem. The theorem also does not cover an internal
change to the arithmetic of the dot itself. Even in scope, it gives
a necessary condition on the transformation. It does not certify
that every signed permutation preserves every bit.

[ExactInputs.lean](ExactInputs.lean) proves the signed-axis, finite
surjectivity and signed-permutation arguments. Its input integers
represent values in units of $2^{-40}$. All entries in the stated
box are exactly representable on this grid. Its numerical observations
are in units of $2^{-73}$, so a unit dot multiplies the input integer
by $2^{33}$ and a $\lambda$ dot leaves the integer unchanged. Only
the specified sparse observations require exact numerical interpretation.
Other output values can be mapped consistently to integers for the
equality comparisons.

The same file proves the group-order implication for one matching.
The transition from hardware to the sparse observations and the
matching decomposition are written arguments. The [reference tests](test_exact_inputs.py)
check the entire numerical box on the CPU for the small product, the
three-term FP32 rounding example, and the last-group condition on
permutations of three to seven groups. [Reproduction instructions](VERIFIER_RANDOMNESS.md#reproduce)
include the Lean and Python commands. The [work accounting question](VERIFIER_RANDOMNESS.md)
is separate from these functional correctness results.
