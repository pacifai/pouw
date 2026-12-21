# What verifier randomness can certify in a single BF16 pass

**Decision.** We have no positive lower bound on fresh inference
arithmetic for an arbitrary provider from verifier randomness alone.
We can prove a limitation when all evidence comes from the same
numerical transcript. We can also restrict which separate operand
encodings could preserve exact outputs. Neither argument covers
every possible one-pass protocol.

The [earlier arithmetic bounds](ARITHMETIC_RESULTS.md) concern sizes
of programs in specified classes. Even the [weight-only check](WEIGHT_ONLY.md)
needs a fixed graph that is correct on an entire probe domain. A proof of
one requested inference does not establish those premises.

## 1. The claim we want

Fix the accounting window and the unit of work before the protocol.
For example, count scalar products executed as part of the declared
native forward passes inside that window. Do not include evidence
generation, reading or writing a proof, work outside the window or
an independent computation. One operation shared by multiple claims
counts only once. The target is one native BF16 multiplication for each
declared product, keeping every required output bit.

Allow the provider to choose the model, all client traffic, prompts,
implementation, preprocessing and prior state. It may schedule concurrent
requests, adapt choices to prior interactions and stop. Bind the statement
of each attempt before its challenge. Treat the model, the requested
input, the native numerical specification and any fixed sampling policy
as part of this statement. Include every issued challenge in the
accounting, including retries and attempts that stop without a response.
An aborted attempt receives zero credit.

Let $R$ be the verifier's entire random tape. For **every** allowed
provider strategy and history fixed before the fresh coins, we want

$$
\Pr_R\!\left[
   \sum_{i\in\mathcal I} C_i(R) > W_{\rm actual}(R)
\right]\le \delta .
$$

Here $C_i$ is the credit granted to claim $i$ and $W_{\rm actual}$
counts distinct eligible events. Fix any private coins of the provider
when quantifying over strategies. Specify a horizon or require the
bound simultaneously over all permitted windows. To be useful the
protocol must separately award meaningful credit on honest eligible
work with high probability. Otherwise zero awards meet the inequality
trivially. Correctness of the inference output is an additional property.

## 2. A necessary separation condition

Fix a positive credit level $L$ and compare two admissible histories of
the same bound statement. One is an honest eligible execution. The
second has fewer than $L$ fresh eligible arithmetic events throughout
the comparison. Let $V_1(R),V_2(R)$ include everything the verifier
can observe, including any public history or ledger state it uses.
Couple the runs using the same verifier coins. The decision to grant
at least $L$ is a function of the view and the coins.

If the honest run is granted at least $L$ with probability at least
$1-\alpha$ and the other run with probability at most $\delta$, then

$$
\Pr_R[V_1(R)\ne V_2(R)]\ \ge\ 1-\alpha-\delta.
$$

**Proof.** For every tape, at least one of the following holds. The
views differ, the honest run misses the award, or the second run receives
it. Otherwise the same decision rule on the same inputs has two
different outcomes. Sum the three indicator functions and average.

The result also holds for any joint coupling with the right marginals.
Mere variation of message bytes between two independent runs supplies
no such guarantee. In particular, the probability of a mismatch under
one chosen coupling is only a necessary test. A verifier must actually
be able to decide the relevant difference.

### When the view comes entirely from the numerical object

Suppose both views have the form $E(R,S)$, where $S$ is the same object
in both histories and includes everything used by the evidence-producing
computation besides its coins. This can include **every** exact native
accumulator, all operands, the output and all public session data.
The argument also permits $S$ to depend on $R$ if it agrees in both
runs for each tape. Include independent proof coins in the coupling
if required. Then the views agree pointwise, so

$$
1\le\alpha+\delta .
$$

For example, in the pure numerical model, admit histories with prior
state containing the exact numerical object before this request. A
history where it has just been produced and one where it was already
available have the same numerical object. If the evidence interface
depends only on that object and coins, it cannot establish when the
underlying arithmetic occurred. With the same public history and no
independent observation of execution, this rules out even a single
positive unit of **fresh** work at useful completeness and soundness.

This argument is about the evidence interface and the prior state allowed
by the accounting model. It makes no claim about the cost of computing
the object for the first time. It also does not say that a commitment
loses binding or that a correct inference proof loses soundness. The
distinction between the time of signing evidence and the time of the
underlying observation is also explicit in
[RFC 9334 §10.2](https://www.rfc-editor.org/rfc/rfc9334.html#section-10.2).

For an unchanged numerical transcript, a fresh nonce in the commitment
or verifier choices about which numerical values to certify do not by
themselves provide the missing execution observation. A challenge
entering a genuinely different internal computation before the product
would need a separate analysis. Exact final bits alone do not prove
that two internal computations have the same observable state.

## 3. What a positive proof would require

A sufficient statement for each attempt is that, outside an exceptional
event, each awarded unit can be assigned to a distinct actual inference
operation in the window. Assignments for different claims must also be
disjoint. The sum of credits is then at most the number of actual events,
by counting their union. The event identifiers in this statement denote
actual occurrences. Providing a list of claimed identifiers does not
establish this premise.

For a bounded number of adaptive attempts, take an error budget
$\delta_i$ for each issued challenge. If each exceptional event has
conditional probability at most $\delta_i$ for every history before
that challenge, then total probability and the union bound give
$\Pr[\text{any exception}]\le\sum_i\delta_i$. No statistical independence
between attempts is needed. Conditioning only on completed or successful
attempts would be a different assertion. For concurrent claims, require
the assignment jointly for the window or prove the disjointness separately.

[WorkScope.lean](WorkScope.lean) proves the finite-tape separation bound,
the identical-view corollary, the union inequality and the simultaneous
accounting result given event assignments. The passage from conditional
probabilities to per-attempt bounds and any actual link to execution are
outside the formal statements.

## 4. Can the challenge enter the one multiplication?

A natural proposal is to encode the activation and weight matrices
separately using the verifier challenge, perform one native multiplication
and return the product directly. The [exact input theorem](EXACT_INPUTS.md)
proves a numerical restriction. On the full bounded BF16 boxes in that
theorem, the only possible same-box encodings are a common permutation
of the reduction coordinates and matching sign changes. Even some
permutations can be excluded by a rounding condition.

That theorem says nothing about how much work the remaining encodings
require. Joint encodings, a larger representation, a correction step or
a change inside the accumulator instruction fall outside its scope.
For any of these, two independent obligations remain.

1. Establish bitwise equality to the chosen kernel on every admitted
   operand pair and challenge, including its rounding behavior.
2. Establish a lower bound on fresh contributing arithmetic, over the
   verifier coins for each admitted statement and prior history, even
   with preprocessing and across all credited claims.

In particular, proving a cost for computing auxiliary evidence alone
does not meet the second obligation.

The [reversible accumulator study](REVERSIBLE_ACCUMULATORS.md) takes
up the case of a challenge entering the live state. Changing the scale
of that state and the next activation block together satisfies the
first obligation for a bounded sequential reference. The entire coded
trace remains a function of the native trace and coins, so the
equal-view argument still applies in the prior-state model.

### Literature scope

[Komargodski and Weinstein, ESA 2026, §6 and Appendix A](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.2/LIPIcs.ESA.2026.2.html)
describe a randomized rotation with exact cancellation in field
arithmetic. Their candidate has a rank condition and a separate
unpredictability conjecture. Problem 14 explicitly asks about
floating-point arithmetic with rounding. The field identity does not
establish equality for the native sequence of rounded BF16 operations.

[Thaler's verified computation result](https://arxiv.org/abs/1304.3812)
concerns evaluating a specified circuit and efficient verification.
It does not supply a count of operations actually performed by a
particular provider. [REM, §5.2](https://www.usenix.org/system/files/conference/usenixsecurity17/sec17-zhang.pdf#page=9)
illustrates a different premise, using trusted execution and instrumented
instruction counting. That premise is outside the verifier-randomness-only
model and gives no guarantee for the GPU here.

### Reproduce

Use the [study dependencies](README.md#run-locally) and run from the
repository root. These checks need no GPU or model file.

```sh
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/WorkScope.lean
lean +leanprover/lean4:v4.35.0 -DwarningAsError=true scripts/native_bf16/ExactInputs.lean
python -m pytest -q scripts/native_bf16/test_exact_inputs.py
```
