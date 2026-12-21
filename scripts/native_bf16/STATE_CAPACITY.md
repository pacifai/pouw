# A bound for 32-bit scalar accumulators

**Result.** For an evaluator that updates a previous scalar from one
activation coordinate at a time, a finite set of BF16 probes can force
the last $h_t$ updates of each selected checkpoint to be distinct from
those of every other selected checkpoint. The count $h_t$ can vary
across prefix endpoints. The evaluator may use cancellation,
repeated reads of the same coordinate, nonmonotone arithmetic and reuse
of every computed state across any number of outputs.

The proof compares how many answers have to be distinguished on a
correctness domain with the number of possible values of one shared
state. It charges arithmetic updates. Storing, copying or transmitting
a value costs zero in this argument.

## 1. Evaluator and target

Use the [complete native BF16 transcript](TRANSCRIPT_BOUNDS.md#1-definition-and-hardware-assumptions)
for $m$ activation rows of length $k$ and fixed BF16 weights $W$.
A checkpoint specifies a row $i$, feature $j$ and prefix endpoint $e$.
It requires the raw FP32 accumulator after the first $e$ product terms.

Use a fixed scalar dataflow graph, correct on the actual request and the
probe inputs below. The graph executes in full on the request. Weight
preprocessing, including choosing all instructions and wires, is free and
can use the entire matrix. Use the same prior state, independent of the
current activations, on all the probes. Fix any coins for which these
correctness conditions hold.

* A starting scalar is constant or a function of one raw activation.
  Unary functions of a scalar, fixed parameters, fanout and copies are
  free. Each update produces at most $2^{32}$ possible state values
  before any fanout, including all flags visible downstream.
* One charged update reads one prior scalar state and one fixed raw
  activation coordinate, possibly through a unary function, and produces
  one scalar state. Its function can be arbitrary. The coordinate can
  have been used earlier in the same chain. The prior scalar may be
  shared with any number of other updates or checkpoints. All coordinate
  indices and the choice of prior state are fixed by the graph.
* Each requested checkpoint is obtained from one state, allowing a
  unary readout. No separate activation-dependent value can enter that
  readout or an update except as specified above.

For example, a chain of scalar multiply-adds with fixed coefficients has
this form. A fixed set of such chains may share intermediate values.
The restriction is on the number of **previously computed** values
available at a combination. A binary operation on two arbitrary partial
sums needs a separate analysis, as does a wide native instruction unless
a decomposition with these properties is justified. The count is an
arithmetic bound when each charged update is implemented by arithmetic.

### Native numerical hypotheses

Each nonzero weight has magnitude in $[2^{-33},1]$. The target starts
from zero. On the mathematical probes assume finite states, exact
preservation of numerical accumulator values through groups of 16 zero
activations, and the following absolute error condition for each other
16-wide group with exact products $p_r$.

$$
\left|H_g(s)-s-\sum_{\rm group}p_r\right|
\le 2^{-20}\left(1+|s|+\sum_{\rm group}|p_r|\right).
$$

This concerns the **target** instruction. Its internal accumulation
order is left unspecified. Also require the
[unit response property](TRANSCRIPT_BOUNDS.md#1-definition-and-hardware-assumptions)
on zero and unit inputs. These numerical hypotheses are separate from
the evaluator restrictions. The proof leaves the native calculation
unchanged and uses no probe during inference.

## 2. Checkable conditions and lower bound

Choose increasing prefix endpoints $e_t$ from the target transcript
at interval $b$, with $e_t\ge2b$. At each selected endpoint choose
a nonempty feature set $J_t$ and an integer $1\le h_t\le b$.
The features and counts can vary by endpoint. All reduction indices
are zero-based.

1. Each selected feature has at least $2b$ nonzero coefficients
   before its endpoint.
2. For any two distinct features $j,\ell\in J_t$, one can choose
   exponents $s_j,s_\ell\in\{0,\ldots,6\}$ for this pair, and define
   $V_{qr}=2^{s_q}W_{qr}$ for $q=j,\ell$. At least $2h_t$ indices
   $r<e_t$ satisfy $V_{jr}\ne0$ and $2|V_{\ell r}|\le |V_{jr}|$.
   The reverse condition must also hold on at least $2h_t$ indices
   **using the same exponents**. Call the former positions dominant
   for $j$ and the latter dominant for $\ell$. The two sets cannot
   intersect. This rescaling is only for comparing numerical values
   and their ideal references. The proof does not scale the actual
   weights or change the inference.
3. Between consecutive selected endpoints $e_{t-1},e_t$ each
   $j\in J_t$ has at least $h_t$ nonzero weights at indices
   $e_{t-1}\le r<e_t$.

Dense matrices meet the first and third conditions automatically
for complete blocks. The second condition is a property of the
chosen features at that particular endpoint.

**Theorem.** Under these conditions the number of scalar updates
for the complete transcript is at least

$$
G\ \ge\ m\sum_t |J_t|\,h_t .
$$

For example, consecutive dense blocks of width $b$ permit $h_t=b$
when the directional counts in condition 2 reach $2b$. With one
qualifying feature the second condition is empty. The result applies
to a chosen matrix and the certified sets of features. No statistical
assumption on weights is used. It gives no uniform fraction over
arbitrary matrices outside these conditions.

### Proof by separation of the last updates

Follow the designated prior-state edge backwards from each checkpoint,
skipping unary operations. Each update can introduce at most one new
raw coordinate. A chain of $u$ updates depends on at most $u+1$ raw
coordinates even with rereads. Unit response requires dependence on at
least $2b$ coordinates for each selected checkpoint by condition 1.
Every such chain has at least $2b-1\ge h_t$ updates.

Consider the set of the last $h_t$ updates on each chain. If two sets
intersect at an update $g$, each suffix **after** $g$ can use at most
$h_t-1$ raw coordinates for its own endpoint $e_t$. Write $S$ for
the union of these read sets. Thus $|S|\le2b-2$, and if both endpoints
are $e_t$, then $|S|\le2h_t-2$. All uses of data from before the suffix
must go through the value at $g$, apart from these specified reads.

* For distinct features on the same activation row at the same endpoint,
  at least two dominant coordinates of each type survive outside $S$.
  These four coordinates are distinct. Section 4 gives more than
  $2^{32}$ distinguishable pairs of checkpoint values by varying
  just those four coordinates, with all others zero. Both suffixes
  then see constant raw inputs, so the pair is a function of $g$ alone.
* For different activation rows, choose two supported coordinates in
  each row outside $S$ using condition 1. The same proof works with
  zero cross coefficients even if the endpoints differ.
* For the same row at two different endpoints, regardless of the
  features, two supported coordinates of the earlier checkpoint
  survive outside $S$. There is also at least one supported coordinate
  of the later checkpoint between the endpoints omitted by the later
  suffix by condition 3. The earlier suffix is allowed to read this
  intervening coordinate. Section 5 shows that even in this case $g$
  must distinguish more than $2^{32}$ inputs.

Each case contradicts the state capacity. Thus the sets of last updates
are pairwise disjoint. Counting them proves the theorem. This
disjointness is a conclusion about particular operations. The
activation coordinates read by their two operands can overlap freely.

## 3. Common numerical estimates

All probes start from an all-zero input. At most four coordinates change.
For a feature with analytical scale $2^s$, let $A$ be the sum of the
absolute exact products in its prefix after scaling. The absolute
error $E_u$ from the ideal scaled sum after $u$ groups with nonzero
activations satisfies

$$
E_0=0,\qquad
2^{20}E_{u+1}\le (2^{20}+1)E_u+A+2^s,\qquad
E_u\le\frac{u(A+2^s)}{2^{20}-u}.
$$

Indeed the prior scaled state is bounded by the sum of preceding
absolute scaled products plus $E_u$. Apply the triangle inequality
and [the recurrence induction](ProbeLabels.lean) with constant
$A+2^s$. Groups of zero activations preserve the numerical value, so
$u\le4$ regardless of their spacing.

For each chosen coordinate normalize the selected nonzero coefficient
by a signed power of two, putting the resulting coefficient in
$[3/4,3/2)$. This means multiplying the **mathematical probe value**
by that signed power. The exponent of this power is in $[-6,33]$
for the scaled coefficients and in $[0,33]$ for unscaled coefficients.
Every probe specified below includes its coordinate's normalization.
All resulting inputs are zero or normal BF16. The largest possible
exponent is $93+33=126$, and the smallest nonzero probe remains well
above BF16 underflow.

For the one-dimensional main probe values in Section 5 use the set

$$
P=\{\pm p/128: p=128,\ldots,251\},\qquad
|P|=248,\qquad M=\max_{x\in P}|x|=251/128.
$$

Distinct elements differ by at least $1/128$. At two distinct integer
exponents $d<d'$, the distance between $2^d x$ and $2^{d'}x'$ in units
of $2^{d'}$ is at least $1-M/2=5/256$.

## 4. Distinct features at one endpoint, or different rows

Use two coordinates for the first checkpoint and two for the second,
as selected in Section 2. Normalize the corresponding dominant
coefficient of each. For different rows take the coefficient belonging
to the coordinate's own output, with zero in the other output, and use
$s=0$. Group one coordinate from each checkpoint into a main pair and
the remaining two into a fine pair.

Let $B,C$ be the two $2\times2$ coefficient matrices for the main
and fine pairs after scaling and normalization. A column of either
matrix has a positive diagonal entry and its other entry has magnitude
at most half that diagonal entry. Such a matrix factors as
$(I+F)\operatorname{diag}(a_1,a_2)$, where $F$ has zero diagonal and
maximum absolute row sum at most $1/2$. The triangle inequality gives

$$
\frac12\min_i a_i\,\|v\|_\infty
\le \|(I+F)\operatorname{diag}(a_1,a_2)v\|_\infty
\le \frac32\max_i a_i\,\|v\|_\infty .
$$

The main diagonal coefficients lie in $[3/4,3/2)$. Consequently the
main minimum gain is at least $3/8$ and the maximum absolute row sum
is at most $9/4$.

### Probe values

Use exponents $d=16,\ldots,87$. The main pair of probes before column
normalization is $2^d x$, where $x_i=p_i/128$ for integers
$-251\le p_i\le251$ with $\max_i|p_i|\ge128$. Thus
$1\le\|x\|_\infty\le M$. There are $503^2-255^2=187{,}984$ main pairs.

For a fine diagonal entry $c_i=C_{ii}$ take $q_i=\lceil20/c_i\rceil$.
Use the fine pair $2^d z$, where
$z_i=q_i t_i/(16\cdot2^{14})$ for integers $t_i=-9,\ldots,9$.
This remains exactly representable in BF16 because
$|q_i t_i|\le27\cdot9=243$. The ideal scaled output pair is

$$
2^d\left(Bx+D t/2^{14}\right),\qquad
D=C\operatorname{diag}(q_1/16,q_2/16).
$$

Since $20\le c_i q_i<20+c_i$, the diagonal of $D$ lies in
$[5/4,43/32)$. Its minimum gain is at least $5/8$ and its maximum
absolute row sum is at most $129/64$.

### Separation

At most four groups contain nonzero activations. In units of $2^d$
the absolute error per observed scaled coordinate is at most

$$
\frac{4\left((9/4)M+(129/64)9/2^{14}+2^{-10}\right)}{2^{20}-4}
<17\cdot10^{-6}.
$$

The additive term uses $2^s/2^d\le 2^{-10}$.

For two probes, compare the ideal outputs in units of the larger
power $2^d$. If the exponents differ, the main input vectors have
distance at least $1-M/2=5/256$ in the maximum norm. If the exponent
is the same and the main vectors differ, their distance is at least
$1/128$. In either case the output distance is at least

$$
(3/8)/128-(129/64)18/2^{14}>7\cdot10^{-4}.
$$

Otherwise distinct fine pairs give distance at least
$(5/8)/2^{14}>38\cdot10^{-6}$. Both margins exceed twice the error
bound. Consequently the observed pairs are all distinct. The number
of distinct pairs is

$$
72\cdot187{,}984\cdot19^2=4{,}886{,}080{,}128>2^{32}.
$$

## 5. Earlier and later endpoints in one row

Use unscaled weights. Put two probe values $X$ on old coordinates
outside both suffix read sets, and one probe value $Y$ on the intervening
coordinate outside the later suffix read set. Normalize the old
coefficients using the earlier feature, and the intervening coefficient
using the later feature. The resulting positive coefficients $a,c,d$
lie in $[3/4,3/2)$. Choose the values independently.

$$
X=2^u(x,z),\qquad
x\in P,\quad z=t/2^{15},\quad t=-62,\ldots,61,\quad u=0,\ldots,25,
$$

$$
Y=2^v y,\qquad y\in P,\quad v=71,\ldots,93 .
$$

The earlier ideal result is $2^u(ax+cz)$. The later ideal result
contains the term $2^v d y$. Its contributions from the two old
coordinates can have different coefficients because the feature
may differ.

**The earlier state determines $X$.** At most two groups contain
nonzero activations in the earlier prefix. Put $Z=62/2^{15}$. The
error in units of $2^u$ is bounded by

$$
\frac{2\left((3/2)(M+Z)+1\right)}{2^{20}-2}
<8\cdot10^{-6}.
$$

Comparing in units of the larger scale, differing exponents or main
values give separation at least $(3/4)/128-3Z>0.00018$ after allowing
both fine terms. Otherwise two fine values differ in their weighted
contributions by at least $(3/4)/2^{15}>22\cdot10^{-6}$. Thus the
observed earlier value uniquely identifies $X$.

**The later state determines $Y$ despite the old terms.** For an old
coordinate, the unscaled later weight has magnitude at most $2^{33}$
times the magnitude of the nonzero earlier weight. Since $v-u\ge46$,
in units of $2^v$ the sum of the absolute old contributions is at most
$(3/2)(M+Z)2^{-13}<3\cdot2^{-13}$. The distance of the later
observation from the single new contribution, in the same units, is
therefore bounded by

$$
3\cdot2^{-13}+
\frac{3\left((3/2)M+3\cdot2^{-13}+2^{-71}\right)}{2^{20}-3}
<4\cdot10^{-4}.
$$

Distinct new contributions differ by at least $(3/4)/128$ in units
of the larger scale, enough to determine $Y$.

**Counting shared states.** Suppose two inputs give the same value
at $g$. The later suffix sees only fixed raw inputs. Hence the later
observations agree, forcing equality of $Y$. The earlier suffix may
read $Y$, but its raw inputs are now also the same. Therefore the
earlier observations agree and force equality of $X$. This argument
does not require the earlier computation to avoid later coordinates.

Consequently the shared state must distinguish all

$$
(26\cdot248\cdot124)(23\cdot248)=4{,}560{,}644{,}608>2^{32}
$$

possibilities. This completes the remaining case.

## Scope

The theorem gives a deterministic arithmetic count for a restricted
family of graphs. The probes need to be legal inputs to the same graph,
including joint variation across activation rows. Repeated calls can be
included as additional rows if this joint correctness condition holds.
Alternatively apply the bound separately under fixed prior state and a
valid probe domain for each call.

These are hypotheses on the evaluator, its correctness domain and
the native arithmetic. Checking the weights establishes only the
coefficient conditions. The proof does not certify an unknown program,
the numerical behavior of a particular GPU, or the time represented by
one scalar update.
