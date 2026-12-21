# Can a fresh challenge change the BF16 accumulator reversibly?

**Result.** A single pass over the products can change the accumulator
and recover every bit in a bounded reference matmul. We scale the
accumulator **and** the next activation block. Every scaled checkpoint
is determined by the clean checkpoint and the challenge. We have no
positive lower bound on fresh inference work from that evidence.

| Design | Numerical result | Implication for work |
|---|---|---|
| Change the incoming accumulator alone, with one reversible numerical code per state | Under §2 the raw numerical state must stay unchanged | No fresh signal in those values |
| Change the accumulator and activations together | Exact for all inputs in §3 and every allowed schedule | The view still depends only on the clean trace and coins |
| Let different histories of the same numerical state have different codes | §5 bounds space in a single 32-bit word | Fresh work remains an open question |

## 1. What exact recovery says

Fix the challenge, step, common public parameters and other coins.
A prefix $p$ of the computation has a native state $s(p)$ and a coded
state $z(p)$. These can be whole matrices of register bits. Exact
recovery requires $D(z(p))=s(p)$. Thus identical codes imply identical
native states. The converse is a **separate** condition, called
canonicality here. Every prefix reaching the same native state must
give the same code at this step.

Under both conditions there is a unique bijection $E$ between reachable
native and coded states. Define $E(s(p))=z(p)$, which is well defined
by canonicality, and use $D$ as its inverse. If $H$ is the native step
on a group of products $u$ and $K$ the coded step including any input
transformation, the following identity is necessary and sufficient
on admitted transitions.

$$
K_t(E_{t-1}(s),u)=E_t(H_t(s,u)).
$$

This follows by substituting the two encodings at the ends of each
transition. No inverse for the rounded addition is needed. Existence
of $E$ in this argument gives no bound on the cost of evaluating it.
[ReversibleState.lean](ReversibleState.lean) checks the representation
and transition lemmas and equality of the coded traces given equal
native traces.

## 2. What if the BF16 operands stay unchanged?

**Claim.** Consider the reference arithmetic of §3 with a full box of
admitted inputs, including zeros. At a fixed group $t$, allow an
arbitrary finite FP32 matrix $A(p)$ to enter the group, chosen using the
prefix and challenge before seeing the group's operands $u$. Require
the raw group result to be a single reversible numerical encoding $E$
of the native result for every prefix and every legal next group.
Then $A(p)$ equals the native incoming matrix and $E$ is the identity
on all reachable results. This claim identifies the two signs of zero.

The encoding may mix entries and change with the step. The same $E$
must apply across the operand domain at this step. The claim does not
cover encoders specialized to each operand pair, auxiliary state used
to decode, or a requirement only on the final BF16 output.

**Proof.** Write $H$ for one group and $s$ for the native incoming
matrix. The required equation is $H(A(p),u)=E(H(s,u))$. A zero group
leaves any finite matrix unchanged, hence $A(p)=E(s)$. It follows that

$$
H(E(s),u)=E(H(s,u)).
$$

First show that $C=E(0)$ is zero. Two facts about round-to-nearest FP32
suffice.

* If some $|C_{ij}|\ge 2^{-25}$, adding $2^{-60}$ to this entry rounds
  back to it. Even the smaller neighboring gap is at least $2^{-49}$.
  A single outer product with one activation and one weight equal to
  $2^{-30}$ and other entries zero realizes just this increment. From
  native zero the increment is nonzero. The displayed equation would
  assign two distinct results the code $C$, contradicting recovery.
* Thus every entry has magnitude below $2^{-25}$. Adding the matrix of
  ones rounds every entry to one. Subtracting it gives zero. Each
  update uses one outer product of BF16 values. For $t\ge 2$ both zero
  and the matrix of ones are possible incoming states. Applying the
  displayed equation twice gives $C=0$ since the native updates also
  return to zero. At $t=1$ use both updates in order inside a single
  group, which works for the sequential reference.

For any native prefix shorter than $t$, append zero groups to bring
its length to $t-1$. The displayed equation therefore applies at every
state reachable in fewer than $t$ groups with the **same** $E$. Starting
from zero, induction gives $E(s)=s$ through length $t$. The zero-group
identity gives the claim for $A$ as well.

The Lean lemmas `fixed_init` and `fixed_code` check the abstract
two-case argument and induction. The FP32 spacing, valid input groups,
padding argument and first-group case are justified above. This proof
is about the state reaching the arithmetic, before any postprocessing.

## 3. A single pass with reversible changes of scale

For output $XW^\top$, use BF16 inputs and sequential FP32 additions
rounded to nearest with ties to even, starting at positive zero.
A group is 16 consecutive reduction coordinates. For each activation
row and group let the verifier select an integer $q_t$ in $[-32,32]$.
Suppress row indices and take $q_0=0$ and $Z_0=S_0=0$.

$$
\begin{aligned}
S_t &= H(S_{t-1},X_t,W_t),\\
Z_t &= H(2^{q_t-q_{t-1}} Z_{t-1},\,2^{q_t} X_t,\,W_t).
\end{aligned}
$$

The second line is the entire product computation in `scaled_matmul`.
The weight values stay fixed. Rescale the previous FP32 state and the
next BF16 activation block, then accumulate using the same order. At
the end scale by $2^{-q_T}$ **before** converting to BF16. There are
$mnk$ scalar products for an $m$ by $n$ result of reduction width $k$.
Extra scaling touches $mk$ activation elements, $mn$ state elements
per group and $mn$ final elements. No second product or full trace
buffer is needed. This changes the activation range and includes a
final conversion, outside the [same-box theorem](EXACT_INPUTS.md).

**Exactness for every permitted input.** Allow zeros of either sign
and finite nonzero BF16 magnitudes from $2^{-33}$ to $2^{10}$ in both
inputs. Require $1\le k\le 16384$ and whole groups. The reference
rejects other inputs. First reason with unbounded exponents.

1. Each input is a multiple of $2^{-40}$. Each exact product is a
   multiple of $2^{-80}$, has at most 16 significant bits and magnitude
   at most $2^{20}$. FP32 can represent it exactly.
2. FP32 rounding preserves this grid. Where the spacing is finer, the
   grid point is already exact. Coarser spacings are multiples of the
   grid. By induction any nonzero partial sum has magnitude at least
   $2^{-80}$, even with cancellation.
3. After $j$ products the magnitude is at most
   $j\,2^{20}(1+2^{-24})^j < 2^{35}$ by induction on the relative
   rounding error. For $j\le 2^{14}$ the power is bounded above by
   $1/(1-j\,2^{-24})<2$.
4. The scaled nonzero activations lie in magnitude between $2^{-65}$
   and $2^{42}$. Scaled nonzero products and partial sums stay between
   $2^{-112}$ and $2^{67}$. All are in the normal exponent range.
   A change of scale by up to 64 exponent steps takes a representable
   state directly to another safe endpoint.

Positive power-of-two scaling therefore commutes with each rounded
update, including ties and signed zeros. Induction gives
$Z_t=2^{q_t} S_t$ at every boundary. Inverse scaling recovers each FP32
word exactly, so the final BF16 conversion has identical input bits.

This is a CPU arithmetic model. [NVIDIA's PTX specification](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#asynchronous-multiply-and-accumulate-instruction-wgmma-mma-async)
leaves aspects of accumulation order, rounding and subnormal handling
unspecified. [Measurements on H100](https://arxiv.org/pdf/2512.07004#page=11)
report grouped BF16 accumulation with alignment truncation. Transferring
the proof to a specific GPU kernel requires proving that its group update
commutes with the selected scales on the admitted range.

## 4. How much fresh work does this prove?

Use the [work definition and separation condition](VERIFIER_RANDOMNESS.md#2-a-necessary-separation-condition).
The provider chooses weights, requests, implementation and prior state.
Count fresh arithmetic contributing to the declared inference once.
Exclude evidence generation and auxiliary work. Fix a positive target
$L$ and require useful completeness on the admitted workload.

In §3, even the **entire** live trace is a function of the native trace
and the schedule. Each coded word is an exact change of exponent of one
native word. A verifier seeing only the public statement, coins and
evidence derived from those values observes the same thing in any two
histories supplying the same numerical object with the same coins.

Fix one statement and both initial states **before** drawing the challenge.
Give them identical public history. One run performs fresh inference. In the
other the complete clean numerical object is already available, including
the operands and all signed-zero bits. Require the interface to admit
the same numerical evidence in both histories. For §3 the transformation
from clean to live states is fixed for all challenges by the displayed
formula. Given the object, it requires only conversions and evidence
generation, with zero new inference products. Thus one policy applies
across the entire challenge distribution.

Without independent execution observations the decision to award $L$
or more is identical on each paired random tape. If the honest miss
probability is at most $\alpha$ and the probability of such an award
with insufficient work is at most $\delta$, then

$$
1-\alpha\le \Pr[\text{award at least }L]\le\delta.
$$

This rules out any positive fresh-work award at $\alpha+\delta<1$ for
this interface under these premises. The result applies even if all
checkpoints are verified. It places no bound on the cost of computing
the clean trace in the first place. [WorkScope.lean](WorkScope.lean)
checks the equal-view argument for finite random tapes.

**Remaining question.** Could a single pass carry information about
the actual sequence of operations beyond a reversible function of the
native checkpoints? A candidate needs a proof that producing that
information forces fresh *contributing* arithmetic for every admitted
request and prior history. Merely using another register, or requiring
expensive processing of a code, would leave this obligation open. The
results here do not decide all protocols that preserve only final bits.

The [history experiment](HISTORY_STATE.md) tests a wider state and
shows how the equal-view condition applies when prior checkpoints feed
back into the live multiplication.

## 5. Can one FP32 word also encode independent history?

This is a separate storage bound for a wider input domain. Consider
one scalar accumulator, a fixed challenge and a decoder using only
its codeword and public parameters common to all the prefixes below.
Require that every challenge supports the entire family of states.
Admit all normal BF16 inputs and zero. Require exact sparse updates and
preservation of representable partial sums on zero groups. This uses neither
the bounded operand box of §3 nor the sample weights.

With three groups, fix one weight to one in each group and the others
to zero. For sign $\sigma\in\{-1,1\}$, exponent $e=-103,\ldots,127$
and a 24-bit normalized integer $M=2^{16}a+2^8 b+c$, choose the
three active BF16 activations

$$
\sigma a2^{e-7},\qquad \sigma b2^{e-15},\qquad \sigma c2^{e-23}.
$$

Here $128\le a\le255$ and $0\le b,c\le255$. Each term is zero or
normal BF16. The partial sums have at most 8, 16 and 24 significant
bits. The result is exactly $\sigma M2^{e-23}$. Including zero, at
least $N=231\cdot 2^{24}+1=3{,}875{,}536{,}897$ distinct numerical
states are reachable at the same boundary.

* To also recover $b'$ independent label bits for **every** such state,
  a $w$-bit word must satisfy $2^w\ge N\,2^{b'}$, so $w\ge32+b'$.
  Even one such bit requires 33 bits.
* Each state must have at least one code. Every state with multiple
  codes uses at least one extra word. At least
  $2N-2^{32}=3{,}456{,}106{,}498$ states therefore have exactly one
  possible 32-bit code for a fixed challenge.
* Average the count over any nonempty finite list of challenges, with
  repetitions. Some **single state fixed before the draw** has a unique
  code for a fraction at least $(2N-2^{32})/N$ of the draws, about
  89.18%. Its unique code can still vary with the challenge.

[StateWidth.lean](StateWidth.lean) checks the digit construction in
units of $2^{-126}$, distinctness, capacity and averaging. The connection
to sparse numerical updates is a premise. This does not bound a joint
code over many entries, imply canonicality of a whole trace or count
arithmetic operations.

## 6. CPU measurements and reproduction

The [experiment](scaled_state.py) compares two arithmetic paths.
The test harness evaluates each path clean and scaled. Each scaled
path by itself uses one product pass. Schedules use nonzero shifts
from $-32$ to $32$ with seed 815 for reproducibility. There is no
live verifier in this test.

**Per-group scales.** The sequential reference expands BF16 values
exactly to FP32 for the updates in §3. Compare raw FP32 bits at every
16-term boundary and BF16 bits after final decoding against that same
reference without scaling.

| Product | Rows | FP32 words checked | Live words changed | Decoded FP32 mismatches | BF16 outputs | BF16 mismatches |
|---|---|---:|---:|---:|---:|---:|
| Layer 0 output | 1, 16, 24, 128 | 177,209,344 | 177,209,344 | 0 | 692,224 | 0 |
| Layer 20 query, key and value | 1, 16, 24, 128 | 265,814,016 | 265,814,015 | 0 | 1,038,336 | 0 |
| Synthetic query times key | 1, 128 | 8,454,144 | 8,454,143 | 0 | 1,056,768 | 0 |
| Synthetic probability times value | 1, 128 | 8,454,144 | 8,454,144 | 0 | 16,512 | 0 |
| **Total** | **12 cases** | **459,931,648** | **459,931,646** | **0** | **2,803,840** | **0** |

**One scale per row.** The second path, `scaled_linear`, uses a single
ordinary PyTorch CPU BF16 `linear` call. Its internal states are opaque.
Hold the first shift of each row fixed over the reduction, scale the
activation, call the operator with the original weights and undo the
scale on its BF16 output. This tests the library's actual output
rounding. It does not expose or measure its FP32 checkpoints.

| Product | Decoded BF16 mismatches against clean CPU linear | Clean sequential reference vs clean CPU linear |
|---|---:|---:|
| Layer 0 output | 0 | 266 |
| Layer 20 query, key and value | 0 | 383 |
| Synthetic query times key | 0 | 66 |
| Synthetic probability times value | 0 | 7 |
| **Total across 2,803,840 outputs** | **0** | **722** |

The clean paths already disagree. A proof for the sequential reference
does not establish library equivalence. The zero in the first column
is an observation for these inputs on PyTorch 2.6.0, arm64 CPU, six
threads. Generalization to other inputs or hardware is unproved.

Repeated runs produced identical reports. Counts are for one run.
The [fixtures](study.py) use two Llama 3.1 8B projection weight
matrices and generated activations. Attention products are isolated
synthetic examples with one head. These measurements cover neither
full inference nor a fused attention kernel. Changes in live words
measure numerical variation only. No GPU timings or work credit
follow from this experiment.

Use the [study environment and BF16 sample](README.md#run-locally)
from the repository root.

```sh
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/ReversibleState.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/StateWidth.lean
python -m pytest -q scripts/native_bf16/test_scaled_state.py
python scripts/native_bf16/scaled_state.py data/native.safetensors
```
