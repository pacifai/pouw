# Can the challenge change the individual BF16 products?

**Result.** A verifier-selected fraction bit can change every nonzero
scalar product and still allow exact recovery before accumulation. We
tested this on 7,358,906,368 products in a CPU reference. It requires
a signed shift and a correction per product. Hopper's BF16 matrix
instruction exposes the accumulated result, with no per-product
correction point. Moving this correction after each 16 terms changed
870 of 2,803,840 final BF16 outputs in the reference.

No positive lower bound on fresh inference products follows. The
arithmetic result and the work required of an arbitrary provider
are separate questions. **Keep fresh-work credit at zero.**

## 1. Scope of the published results

| Source | What it supports | Remaining requirement here |
|---|---|---|
| [Komargodski and Weinstein, ESA 2026, §§4–6](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.2/LIPIcs.ESA.2026.2.html) | Arbitrary matrix inputs, fresh randomness and a time-based security definition with preprocessing. The low-rank construction uses field arithmetic and a conjecture on intermediate computations. | Problem 14 asks about floating-point arithmetic with rounding. The field cancellation identity alone does not give native BF16 equality. |
| [Floating-point scheme, Assumption 1](https://pearlresearch.ai/Pearl_Whitepaper.pdf#page=4) and [FP8 certificate specification](https://pearl-research-labs.github.io/pips/pip-0003/) | Quantized-subspace hardness for perturbed, quantized operands. Reproducibility applies to the specified encoded computation. | The corrected product has FP8 quantization error. The hypothesis concerns a different distribution and arithmetic from selecting BF16 fraction bits. |
| [FlashProve, BF16 exact sums](https://www.anthropic.com/research/progress-on-flashprove) | A reference computation with explicit numerical semantics for proving inference statements. | The authors describe rounding that differs from GPU computation. Correctness under that reference supplies no count of fresh GPU operations. |
| [NVIDIA PTX 8.5, BF16 WGMMA](https://docs.nvidia.com/cuda/archive/12.6.2/pdf/ptx_isa_8.5.pdf#page=471) | The warp-group matrix multiply-accumulate instruction reduces 16 coordinates and exposes FP32 accumulators. | Individual product words are internal. The specification leaves accumulation order, rounding and subnormal handling unspecified. |

[Empirical tensor-core models](https://arxiv.org/pdf/2512.07004#page=11)
also document alignment truncation in H100 BF16 arithmetic. The
sequential reference below makes no assumption that Hopper implements
its exact reduction order. I found no published result in these sources
establishing the conjunction of native BF16 identity, one ordinary
Hopper multiplication and a positive worst-case fresh arithmetic bound
for provider-selected operands and prior state.

## 2. One altered significand product and one correction

Use the [bounded CPU reference](REVERSIBLE_ACCUMULATORS.md#3-a-single-pass-with-reversible-changes-of-scale).
Each operand is zero or a finite BF16 number with magnitude in
$[2^{-33},2^{10}]$. For each nonzero activation
$x=\sigma m 2^{e-7}$ with $128\le m\le255$ choose one of the seven
explicit fraction bits $b\in\{0,\ldots,6\}$. Flip it, preserve the sign
and exponent, and leave the weight $w$ unchanged. The difference
$\Delta=x'-x$ is a signed power of two with exponent $e-7+b$. Compute

$$
p'=x'w,\qquad p=p'-\Delta w.
$$

A sign and exponent change to $w$ gives the correction. The first
operation is the only multiplication of two variable significands.
If either operand is zero, preserve the signed zero of the product.
The implementation leaves zero activations alone.

**Exactness.** Each nonzero product of two BF16 numbers needs at most
16 significant bits. The altered activation stays in the original
exponent bin. The two products are in the normal FP32 range and are
exactly representable. The correction exponent shift is in $[-40,9]$,
so the correction magnitude is between $2^{-73}$ and $2^{19}$ for
nonzero operands and has at most eight significant bits. The exact
difference is the original FP32-representable product. Correctly rounded
subtraction therefore returns it exactly. Inserting that word before
the clean reduction preserves all subsequent bits by induction.

The [reference](product_state.py) expands BF16 operands losslessly to
FP32, flips the chosen activation bit and uses the weight's bit pattern
to obtain the signed shift. It evaluates $mnk$ altered products once
for an $m$ by $n$ result. Each term also needs integer operations and a
subtraction, of order $mnk$ overall. It processes groups of 16 terms at
a time. This is a scalar arithmetic construction. It is not a single
call to a BF16 tensor-core kernel.

### What rounding can discard

Consider two single-output runs with zero initial accumulator. In the
first group only the first two coordinates are nonzero. The first
activation is 1 with weight 1.5. The second weight is $5\cdot 2^{-27}$.
Flip fraction bit 6 in every nonzero activation. The second group
contributes $-1$ times $1.5$ and all other terms vanish.

| Run | Second activation | Clean first checkpoint | Encoded first checkpoint | Clean final BF16 |
|---|---:|---:|---:|---:|
| A | 1.5 | $1.5$ | $2.25$ | $0$ |
| B | 1.75 | $1.5+2^{-23}$ | $2.25$ | $2^{-23}$ |

The two clean second terms straddle the halfway point $2^{-24}$ above
1.5. The encoded second terms both round away at 2.25. Each activation
change, including the second one of $-0.5$, is identical across runs.
Consequently even the **entire list of correction terms** and the
rounded encoded group results coincide. A decoder receiving only these
observations cannot produce both required outputs. The example assumes
FP32 rounding to nearest with ties to even. It covers sequential sums
and a single rounding of each of these particular groups. It makes no
claim about a decoder with additional operand information.

## 3. Can the product decode itself?

Restrict to positive operands with one fixed exponent per side and write
$S=\{128,\ldots,255\}$ for the integer significands. Consider two
independent maps $f,g:S\to S$ fixed across all operand pairs for a
fixed challenge. Require that the original exact product $xy$ be
recoverable from $f(x)g(y)$ alone. A fixed known common power-of-two
factor can be removed first.

**Single product.** Both maps must be injective by holding one factor
fixed, so both are permutations. The encoded and original products
range over the same finite set. The decoder is therefore a bijection
on reachable products. Equal clean products must have equal codes.
Swapping operands gives $f(x)g(y)=f(y)g(x)$. Thus $f/g$ is constant
and equality of the ranges forces $f=g$.

An [exact enumeration](product_classes.py) classifies these common
permutations. Out of 128 significands, **61 are fixed under every
allowed permutation**. The others admit the following independent
choices.

| Labels to permute | Where to apply that permutation |
|---|---|
| 31 entries having a prime factor that occurs in just that entry of $S$ | Permute those entries freely |
| 67, 71, 73, 79, 83 | Apply the same permutation at multiples 2 and 3 |
| 53, 59, 61 | Multiples 3 and 4 |
| 43, 47 | Multiples 3, 4 and 5 |
| 37, 41 | Multiples 4, 5 and 6 |
| 29, 31 | Multiples 5, 6, 7 and 8 |

To verify necessity, let $n(z)$ count ordered factorizations of $z$
in $S^2$. Start all entries in one class. At each round give $x$ the
sorted multiset of pairs $(n(xy),\mathrm{class}(y))$ over $y\in S$ as
its new class identifier. Both the multiplicity and the multiset are
preserved by an admissible permutation, by induction. Two rounds yield
74 then 76 classes. The non-singleton classes are exactly the 31 entries
and one row per listed multiple in each other family.

For multiples $c,d$ in one family, use a fixed witness $q$ with both
$cq,dq$ singleton entries. The witnesses for the five families in order
are 70, 56, 48, 40 and 30. The equality $(cp)(dq)=(dp)(cq)$ forces
the same label permutation at $c$ and $d$. For sufficiency the checker
verifies all 39 generating adjacent swaps against all 16,384 ordered
pairs and 7,102 product values. The property is closed under composition.
This classification is computer-assisted integer arithmetic.

**Two or more products.** For an exact integer sum, even those
permutations disappear if the decoder sees only the aggregate. Allow
different independent permutations per position. Use $f,g$ now for
their inverses in one position. Freeze all but two positions. Write
$L(a,b)$ for the clean contribution at the other position, where
$a,b$ are its encoded inputs. Decodability requires equal encoded sums
$xy+ab$ to give equal $f(x)g(y)+L(a,b)$.

Compare $128(x+1)+128\cdot128$ and $128x+129\cdot128$.
This forces every successive difference of
$f$ to be the same since $g(128)>0$. The same applies to $g$.
Integer slopes and the endpoints allow only identity or reflection
$x\mapsto383-x$. Swaps force both permutations to agree. Reflection
fails to preserve $128\cdot195=192\cdot130$, since the factor sums
differ. Thus both maps are the identity.

[ProductGroup.lean](ProductGroup.lean) proves this rigidity for a
selected position under slightly weaker assumptions than permutations.
For 16 terms in a common scale, $16\cdot255^2<2^{20}$, so the integer
sums are exact in the sequential FP32 model. Applying the theorem
requires exact recovery of this sum. Restoring the common power of
two requires safe exponents, as in §2. A demand only for final BF16
rounding, exponent changes, joint encodings or extra decoder inputs
falls outside the statement.

## 4. Could separate row and column corrections help?

On the positive grid in §3 there is a constructive exception once
extra information is allowed. Pick any subset $J$ of the 16 positions
and reflect **both** integer significands about 191.5 on those positions.
Given the encoded dot $P'$ and one partial sum from each side, recover

$$
P = P' + 383\left(\sum_{t\in J} x_t+\sum_{t\in J}w_t-383|J|\right).
$$

This follows by expanding $(383-x_t)(383-w_t)$. All integer operations
fit exactly in FP32 for this group. A common sign and exponent within
each operand's group allow an overall signed scale factor within the
exponent range of §2. This formula
recovers an isolated group sum. It does not establish preservation of
an arbitrary incoming accumulator. In the measured fixtures **zero**
of the 459,931,648 pairs of blocks had nonzero entries with uniform sign
and exponent on each side. This is a count for that sufficient condition
only.

### Full signed box with exact additive correction

Consider the [same-domain setup and sparse observations](EXACT_INPUTS.md#1-hypotheses).
Let $M(X,W)$ be the matrix of native numerical outputs. Require a
finite signed domain with canonical zero, numerical sign symmetry
under negating either operand, and the zero and unit probes in the
linked theorem. For each challenge suppose that separate encoders
$F,G$ map each whole operand box into itself. Allow an arbitrary
correction matrix depending on each side and a fixed scalar $c$.
Require the **exact** identity for all pairs

$$
M(X,W)=c M(F(X),G(W))+A(X)+B(W).
$$

Then $A(X)+B(W)=0$ everywhere and $|c|=1$.

1. If $F(X)=F(X')$, the native output difference is independent of
   $W$. Setting $W=0$ makes that difference zero. Unit probes recover
   every entry, so $X=X'$. The same argument applies to $G$. Both
   maps are permutations of their finite boxes.
2. Fix one output entry. For fixed $X$ the sum over every $W$ of the
   native values vanishes by sign symmetry. The encoded sum vanishes
   too, since $G$ permutes the box. The same holds with the operands
   exchanged. Averaging the equation over $W$ makes $A$ constant.
   Averaging over $X$ gives $B=-A$.
3. The maximum absolute native output is positive and unchanged by
   permuting the two boxes, which forces $|c|=1$. Absorb a negative
   sign in one operand. Under the other sparse observations of the
   [exact-input theorem](EXACT_INPUTS.md#2-proof-of-the-necessary-form)
   only matched signs and a common permutation of coordinates remain.

[SideCorrection.lean](SideCorrection.lean) checks the abstract
injectivity and zero-sum arguments in common integer units. For a
matrix-valued table, injectivity uses the whole output. Equivalently,
encode each finite output matrix as a single integer by a linear
combination of its entries with sufficiently separated place values.
This is injective on the finite native outputs and preserves the
additive identity. The averaging step applies entry by entry. One
can clear denominators for a rational scale, or first apply the
averaging argument over the reals as above.

The conclusion needs balance and equality of the displayed numerical
values. A correction jointly depending on both operands, a larger
encoded alphabet, parameter choices specialized to a particular pair,
or an extra rounding step after correction is not covered.

## 5. What this means for proof of work

The required claim is a bound on **fresh contributing products** for
every provider-selected workload, including prior computation. The
[work definition](VERIFIER_RANDOMNESS.md#1-the-claim-we-want) excludes
independent evidence processing. Keep the statement fixed before
sampling the verifier's coins.

The construction in §2 establishes numerical correctness. It does
not establish the time or number of product operations required for
a particular provider to supply the evidence. If evidence observes
only the restored numerical trajectory, the [equal-view condition](VERIFIER_RANDOMNESS.md#2-a-necessary-separation-condition)
applies directly. Exposing altered product words changes the claim.
It would require a separate lower bound for those observations in the
presence of preprocessing. A count of nonzero products that changed in
one honest implementation is insufficient. The published quantized
subspace assumption in §1 supplies no such theorem for this encoding.

**Decision.** Do not port this scalar correction to Hopper for fresh-work
credit. A candidate for that purpose needs both a correction that can
be performed at an available hardware boundary and an independent work
argument for its actual evidence. These results do not rule out every
joint transformation or custom arithmetic instruction.

## 6. Measured numerical effects

The [test harness](product_state.py) draws one bit per activation using
seed 817 and compares against the same unmodified sequential arithmetic.
The early path restores each product. The late path accumulates 16
altered terms into the running FP32 state, independently sums their
signed shifts from zero in FP32 and subtracts that sum once. No accuracy
tolerance is used.

| Product | Rows | Scalar products | Late FP32 checkpoint mismatches | BF16 outputs | Late BF16 mismatches |
|---|---|---:|---:|---:|---:|
| Layer 0 output | 1, 16, 24, 128 | 2,835,349,504 | 150,958,852 | 692,224 | 349 |
| Layer 20 query, key and value | 1, 16, 24, 128 | 4,253,024,256 | 225,953,908 | 1,038,336 | 463 |
| Synthetic query times key | 1, 128 | 135,266,304 | 2,064,972 | 1,056,768 | 51 |
| Synthetic probability times value | 1, 128 | 135,266,304 | 7,699,884 | 16,512 | 7 |
| **Total** | **12 cases** | **7,358,906,368** | **386,677,616** | **2,803,840** | **870** |

The early path had **zero** mismatches on all products, 459,931,648
FP32 checkpoints and all final BF16 outputs. Before correction,
7,357,865,984 product words changed. The remaining 1,040,384 were zero.
Late correction differed at 84.07% of checkpoints and 0.0310% of BF16
outputs. Counts are from one run and reproduced in a second run.

The [fixtures](study.py) include Llama 3.1 8B projection weights,
generated activations and isolated single-head attention. These are CPU
arithmetic comparisons. The harness also calls ordinary PyTorch BF16
`linear` on the same operands. Both the clean sequential reference and
early correction differ from it on 722 outputs, matching the
[earlier control](REVERSIBLE_ACCUMULATORS.md#6-cpu-measurements-and-reproduction).
Late correction differs from it on 797 outputs. These are separate
pairwise comparisons, so the mismatch counts cannot be added.
Nothing here measures Hopper throughput, whole-model token accuracy,
or a production proof.

### Reproduce

Use the [study environment and BF16 sample](README.md#run-locally)
from the repository root.

```sh
python scripts/native_bf16/product_classes.py
python scripts/native_bf16/product_state.py data/native.safetensors
python -m pytest -q scripts/native_bf16
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/ProductGroup.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/SideCorrection.lean
```
