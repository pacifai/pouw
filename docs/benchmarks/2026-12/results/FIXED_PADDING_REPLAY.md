# Fixed-padding replay on the H100

On December 17, 2026, the fixed-padding variant completed a fresh run across all 32 layers of Llama 3.1 8B Instruct. The upstream CPU verifier accepted every reference attention tile. This includes the 73,728 tiles in the final nine layers that the [first run](ISOLATION_RESULTS.md) did not reach.

| Check | Accepted | Rejected |
|---|---:|---:|
| QK, all tiles | 131,072 | 0 |
| PV, all tiles | 131,072 | 0 |
| Dense layers and vocabulary head, sampled winning openings | 136 | 0 |

Every model multiplication in the benchmark plan ran through the protected path, accounting for 15,404,168,642,560 useful MACs across 16 requests of 128 tokens. Repeated rows and padding received no extra credit. No fallback ran. Dense replay sampled one winning tile per projection or head chunk. The result establishes full attention eligibility for this workload and diagnostic challenge. It cannot establish universal dense eligibility, a lower bound on adversarial compute or remote proof of individual packed heads. The diagnostic issued no remote credit.

## Timing and accuracy

| Forward | Median | Paired time vs BF16 | Next-token accuracy | Agreement with BF16 |
|---|---:|---:|---:|---:|
| Native BF16 | 60.71 ms | 1.00× | 36.67% | 100% |
| Integrated PoUW | 140.74 ms | 2.32× | 35.06% | 89.55% |
| Isolated PoUW with fixed padding | 2,111.97 ms | 34.79× | 35.94% | 90.43% |

The six orders of the three arms were each measured once. The paired median slowdown from integrated to isolated was 15.03×. The timer covered token IDs through all 128,256 output logits at every position, including GPU proof capture. It excluded setup, CPU handoff and independent replay. Attention replay took 330.96 seconds. Dense replay took 51.76 seconds concurrently. Only the fixed-padding arm received a new independent audit.

Accuracy and causality measurements matched the previous fixed-padding run. For the isolated arm, all unaffected logits, jackpot keys and tile digests were exactly equal after changing the final 64 tokens, changing only the last token, or replacing one other request. The comparison kept request slots and the diagnostic challenge fixed.

## Reproducibility and spend

The 125 setup files and 74 benchmark files matched the preceding run's source manifests. The run used the same model revision, fixtures, public padding, proof parameters and acceptance policy. The [measurements and layer counts](fixed-padding-replay-20261217.json) include the SHA-256 hash of the full run log. See the [method](https://github.com/pacifai/pouw/blob/8e329c8c3c65b36b16f98d108b6435d49b7d185a/packed_attention/ISOLATION.md) and [source patch](../patches/isolation-b16.patch.gz).

RunPod confirmed termination at 08:04:06 UTC. At $4.39 per hour, the 754 seconds from launch request through confirmed shutdown cost an estimated $0.92. Cumulative estimated GPU spend for these four runs was $7.39, excluding storage and tax.
