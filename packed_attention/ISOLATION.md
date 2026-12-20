# Prefix isolation experiment

Run the isolated copy with the same setup and pinned checkpoint as [the integrated test](INTEGRATED.md), substituting `--suite=isolation` for `--suite=integrated`. Use a fresh output directory. The suite runs the stock BF16 model, the original integrated prefill (A), and a separate-transcript variant (B). All three produce 128,256 logits at each of 16 × 128 positions.

## What changes

In A, each dense activation commitment spans the entire batch. Each attention commitment spans a whole sequence. Altering a suffix can therefore change the challenge for earlier rows, even after ordinary causal masking. In B, each of 200 model operations has 2,048 independent logical products.

* The verifier can derive a job header from a master challenge, the ordered operation number, the fixed request slot and token position. Only the 32-byte challenge field varies. The weights key stays fixed, as in Pearl. The test repeats one diagnostic master to make comparisons deterministic. A deployment needs a fresh, unpredictable verifier challenge, a binding from slots to requests and enforcement of the job schedule.
* A dense product needs four rows for a Pearl tile. The prototype repeats one input four times, uses the four different Pearl noise rows and averages all corrected outputs. It does this also for the vocabulary head. CUDA stacks separate jobs in the same launch, using a separate key for each four-row group. Only one copy counts towards model work.
* For QK, one query packs 32 heads into four rows. Its key bank contains positions zero through the current token. The mean uses that same prefix except for the first token, where centering would give a zero row. Visible keys repeat cyclically to fill 128 rows. A causal mask removes the extra scores before softmax.
* PV uses the visible value bank with the same cyclic extension. Masked probabilities are zero before balancing and the orthogonal time rotation. No future values enter the rotated matrix. The extension can affect quantization and noise even where its exact-arithmetic contribution is zero. Each QK and PV product hashes both 64-column tiles. Model work counts only the causal triangle.

## Fixed padding follow-up

The `--suite=isolation-pad` variant changes only masked key slots in the model arithmetic. It fills them with a fixed table of ±1 signs derived from a public BLAKE3 label. The same table applies to every model, prompt, layer and challenge. There is no search for a table that passes. No future key or value is consulted. The same visible keys, prefix centering, mask, PV construction and accounting apply. A different commitment changes the noise and can therefore change subsequent activations. Any eligibility benefit is empirical. Public padding cannot substitute for an independent argument about useful work when a prefix is short.

This follow-up repeats all three timing and causality arms. It devotes CPU replay to B and uses A as a timing control. The separate integrated suite already audited A on the fixed diagnostic job. Each progress record gives the cumulative number checked, number rejected and a sample of rejections. The final record is emitted only after checking all layers and passing the upstream policy. A timeout leaves an incomplete measurement.

## Validation and scope

The timed region runs from input IDs through synchronized full logits and GPU proof capture. It excludes setup, host handoff and independent CPU replay. Six permutations of the three arm orders balance order effects. Ratios use the median of paired ratios. Accuracy is teacher-forced next-token prediction on the repository's short prose fixtures.

The isolation tests change the last 64 input positions, change just the final token, or replace the final request. For B they compare every unaffected logit, jackpot key and tile digest under the same job schedule. A new master or a new request slot is expected to give new noise. These checks do not test scheduling invariance or KV-cache decoding.

A complete replay checks one winning dense opening per projection or head chunk, plus every reference attention tile, on the CPU verifier. All repeats must match their reference forward. A checks dense owners, attention keys and digests, and logits. B checks all keys, digests and logits. The job threshold is for diagnostics. No missing product, failed proof or causal discrepancy in B is silently replaced by a baseline result.

This preserves the original FP8 parameters, transcript derivation within each product, and tile acceptance checks. It relies on domain-separated BLAKE3 challenges across jobs. There is no security reduction here for correlated and repeated inputs, no proof of the individual packed heads from their aggregate, and no remote enforcement of the transformations or inputs. The measured workload counts each useful MAC once. Repeated rows and padding do not establish a fourfold lower bound on an adversary's work. All source data and results are local diagnostics with zero remote credit.
