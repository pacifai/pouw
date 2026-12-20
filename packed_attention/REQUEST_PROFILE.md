# Per-request vLLM profiling

Use the same H100 environment, checkpoint and prompts as [the per-request benchmark](VLLM_REQUESTS.md). Set `--benchmark-arg=--suite=request-profile` on `packed_attention/run_pod.py` and use a new output directory. The rental runner has an offline `plan` mode. Test locally with the [packed attention test suite](README.md#reproduction).

The benchmark uses the following four paths in the same offline vLLM engine, all with the same synchronous step timing and BF16 model weights.

| Path | Model execution |
|---|---|
| native | Ordinary eager vLLM using FlashAttention |
| eager | Per-request PoUW, launching each operation from Python |
| graph | The same PoUW operations recorded in CUDA graphs for repeated execution |
| pipeline | Graphs with double-buffered loads in the dense projection kernel |

Each four-run block puts every path in every position once. The paired ratios compare the same batch across paths. An unmarked timing includes graph input copies, cache access, proof capture on device and the synchronization at the end of each engine step. One-time preparation and capture, comparison against the reference and independent CPU replay are separate. The native baseline is eager throughout. These measurements do not characterize an optimized production server with different scheduler settings.

## Graph inputs and proof ownership

Keep vLLM's scheduler and token selection outside the CUDA graphs. Capture the model forward and vocabulary projection separately at each of the nine positions. Each replay refreshes the live input tensors, paged cache block tables and write locations. Precomputed weights and scheduled challenge tensors stay resident. The fixed request order and diagnostic challenge let this experiment reuse the schedule across timing passes. A deployment must bind new requests and refresh their challenges.

Capture checks every model product. The replay checks the ordered records and their shapes at every step. Each position keeps its own proof tensors until the end of the generation. The experiment compares all logits, proof keys, tile hashes, encoded operands and packed attention totals against an independent eager run before reuse. It also changes one request and runs a separate teacher-forced continuation to test input refresh. Reusing the graphs for a subsequent request overwrites the buffers. A serving system must finish consuming the proofs or retain them elsewhere first.

The pipeline variant changes how each 64-by-64 output block is loaded. A second shared-memory buffer holds the next 128 input coordinates while the current coordinates are multiplied. It preserves the matrix instructions, order of additions, tile hash, rounding and noise. It never changes eligibility thresholds or removes a product.

## Timing the components

CUDA events bracket disjoint stages in separate runs at prefill and decode steps 1, 4 and 8. The graph timing events are external nodes. The marked graph profiles use the original PoUW implementation at unmeasured steps. Every unmarked benchmark uses the selected implementation at all nine steps. The marked profiles report the engine time remaining outside the measured stages. This includes model operations between products, engine overhead and synchronization. Events can perturb execution. Eager intervals can include idle time waiting for work to be submitted. They do not measure CPU time directly.

The independent verification uses the same policy as the per-request experiment. It replays every attention tile and samples one dense tile per request, product and step, plus the corrected weight columns for the reference greedy generation. Only a complete run passes. The benchmark never grants remote work credit.
