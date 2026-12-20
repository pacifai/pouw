# Long H100 profile and equivalence tests

**The optimization removed 39.7% of the measured gap at the same 75.25% coverage.** The original cost relative to upstream with slot waiting was reproduced within 0.3 percentage points on this rental. End-to-end time fell by 1.5584 s, or 5.83% of our implementation’s time. The residual difference is 2.3652 s. Use the fresh rental as a pair. Absolute seconds differed between hosts.

| Full 24 × 8,192 → 1,024 workload | Individual times, s | Median, s | Relative to the upstream slot-wait control | Mixed steps, s | Full-batch decode, ms per step |
|---|---|---:|---:|---:|---:|
| Upstream, waits for slots | 22.595, 23.009 | 22.802 | reference | 4.726 | 17.47 |
| Our previous implementation at the same threshold | 26.714, 26.727, 26.726 | 26.726 | +17.21% | 8.239 | 17.83 |
| Ours, fused row handling, rotation and stream overlap | 25.078, 25.177, 25.167 | 25.167 | +10.37% | 6.676 | 17.87 |

There was no new mining-off run in this profile. **10.37% is the residual gap against an implementation already doing PoUW.** It does not mean overhead versus ordinary inference is 10.37%. The two upstream calls ran first in their own process. The original and final versions ran three times each in varied order in a second process. Sample sizes are small. No statistical significance is claimed.

Every full trial had the same prompt hashes, useful per-projection counts, scheduler pattern and phase totals as the [previous 75.25% comparison](LONG_H100_RESULTS.md). There were 3,072 complete mining calls and zero eligible declines. The optimized version retains separate 128-row prompt blocks and four-row decode statements within the mixed steps. It leaves exactly the same steps below threshold and the same attention and head products uncovered.

## Where time went

The following CUDA event times are seconds accumulated **only across mixed steps**. One separate trace per configuration used 28 output tokens. This is long enough to reproduce the entire eligible portion of the schedule before any request finished. All 2,944 eligible mixed-step projection calls and 128 pure prefill calls were present. The subsequent 999 full-batch decode-only steps of a complete run contain no PoUW. A dash means the operation is absent as a separately measured stage.

| Stage | Upstream with slot waiting | Original | Direct row handling | Direct handling plus fused Hadamard |
|---|---:|---:|---:|---:|
| Gather, concatenate, restore order and QKV reorder or cast | — | 1.125 | 0.371 | 0.371 |
| Rotation, including fused input work when enabled | — | 0.973 | 0.790 | 0.340 |
| Activation encoding | 0.199 | 0.208 | 0.210 | 0.208 |
| Commitment, noise and left correction preparation | 0.720 | 1.528 | 1.533 | 1.543 |
| Main matrix multiply including hash or hit handling and correction | 2.262 | 2.709 | 2.705 | 2.707 |
| Separate small decode projection and associated copies | — | 0.481 | 0.481 | 0.483 |
| Other bracketed stock operations | 0.009 | — | — | — |
| Remainder of measured mixed-step wall time | 1.563 | 1.294 | 1.297 | 1.303 |
| **Total mixed wall time with instrumentation** | **4.753** | **8.318** | **7.387** | **6.955** |

Upstream folds statistics into commitment and the left correction into noising. Grouping those stages avoids attributing the difference to hashing alone. The original 1.125 s layout line includes 0.244 s for gathering, 0.367 s for concatenation, 0.379 s for restoring order and 0.135 s for the final conversion or QKV reorder. The original 1.528 s preparation line includes 0.863 s for commitment and noise and 0.665 s for the left correction. The remainder includes model and engine work outside the brackets. Event boundaries, launch stalls and overlap limit causal attribution. These are not measurements of pure device occupancy.

## How much headroom might remain

The measured improvement is 1.56 seconds. The following estimates are conditional. In the fused-rotation trace, preparation including the left correction costs about 0.82 s more than upstream and the main multiply costs about 0.45 s more. If a future implementation could recover one quarter to one half of that combined difference and the saving reached wall time one for one, that would save another 0.32–0.63 s. The residual gap would be roughly 9.0–7.6% against the upstream slot-wait control. Reaching a 5% gap would require another 1.23 s. That is almost the entire measured excess in those two groups. They do different work, so parity is an aggressive assumption. No claim about 5% overhead against ordinary inference follows from this calculation.

## What changed and what we checked

1. **Direct row handling.** A single gather applies the fixed signs while collecting scheduled rows. A CUDA kernel writes directly into the final request order from the separate prompt and decode arrays, reversing the QKV permutation in the same pass. This avoids a full concatenation and a second gather.
2. **Fused rotation.** A Triton kernel reads the scheduled rows, applies the signs, does both Hadamard products and stores the result. It retains the intermediate BF16 conversion. We did not remove rotation, change its signs, reduce the noise rank or relax acceptance thresholds.
3. **Overlap.** A second CUDA stream runs the small decode projection while the prompt projection proceeds. The main stream waits before merging outputs. The separate projection still runs. In the uninstrumented 28-output screenings, mixed time went from 7.320 s with direct row handling to 6.889 s with the fused rotation and 6.677 s with overlap. The last difference was about 0.21 s in one short comparison. Only the combined winner and the original received repeated full A/B timings.

For **each** of the three candidates, an audit ran on real activations and compared the new computation with the previous implementation. Every corrected output, activation code plane, scale plane, derived key array and tile digest array matched for 3,072 projection calls. Codes, scales, keys and hashes also matched for all 2,944 secondary decode products. Audit passes forwarded the reference result to the next layer to localize discrepancies. Timed passes used the candidate itself. All PoUW-bearing steps were checked. The unmined tail of 1,024-token generation did not undergo a separate byte comparison. There was no fresh long accuracy test, independent CPU opening audit or security proof in this profile.

The optimization is supported as a numerical and scheduling change on this job. It preserves the measured work, format, evidence and original assumptions for the tested path. Generalization to other layouts, requests, hardware, model inputs or adversarially chosen matrices requires further review. The profile is an isolated prototype restricted to the observed large-step layout. It is not wired into general serving.

See the [profile measurements](profile-h100-measurements.json), [driver](https://github.com/pacifai/pouw/blob/c6092d77a41ac19a8254082618b90376920c9676/packed_attention/long_profile.py), [reproduction guide](https://github.com/pacifai/pouw/blob/c6092d77a41ac19a8254082618b90376920c9676/packed_attention/PROFILE_LONG.md) and [incremental patch](../patches/profile-h100.patch.gz).
