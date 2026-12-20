# Comparing the public Pearl plugin on Blackwell

The Blackwell experiment compares the same plugin with mining switched
on and off. It reuses the local diagnostic gateway from [the five-way
comparison](REQUEST_FIVE.md). It measures Llama 3.1 8B Instruct and an FP8
mixture-of-experts model, Qwen3-30B-A3B-FP8, on one GPU. The small models
allow the measurement to fit on a single B200. Pearl's [FP8 serving
chart](https://teapawt.org/prlnet/article/2131428748830339106) used GLM-5.3.

## Workloads

The short pass reuses the 16 requests with 128 input and nine output
tokens from the earlier H100 comparison. It runs one warmup pair and
five timed pairs in alternating order. The accuracy pass holds token
histories fixed, measuring the change in next-token predictions and
probabilities. It also selects which projections can mine to diagnose
the source of any change. An excluded call returns to Pearl's ordinary
FP8 implementation. Only the full on/off modes enter the timed pairs.

The long pass uses the [InferenceX fixed-length workload
dimensions](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/MODELS.md)
and concurrency labels on Pearl's chart. Each batch of 24, 32 or 48 arrives
at once, with 8,192 input and 1,024 generated tokens per request. Actual
prompts come from the repository's prose sample. Each new request repeats
passages to reach this length. The maximum scheduled token count is 8,192,
so a single engine step can include both prompt tokens and decode tokens
from earlier requests. vLLM uses eager execution, chunked prefill,
synchronous scheduling, no prefix cache and no network transport.

Measure total input plus output tokens per wall second and the number
of output tokens divided by the 90th percentile of request completion
time. The latter includes waiting and prefill time. Explicitly limit the
number of trials to the remaining rental time. Only completed on/off pairs
count. A single pair is a measurement with limited precision.

## Measurement

Each launch records whether the kernel returned a mined output with
hit detection enabled. Record its live rows separately from any padded
rows. Divide the resulting multiply-add count by the model's useful
matrix work, including live causal attention, all output projections
and, for Qwen, the unquantized router and the eight active experts per
token. The public plugin leaves the FP8 experts on the checkpoint's
own implementation. The Qwen checkpoint requires leaving the unquantized
router on its original path as well. This is controlled by
`PEARL_IGNORED_LAYERS` in both modes.

The job stays local, with a hard target. The measurements describe
routing and model behavior. They do not test remote verification,
end-to-end proof delivery, adversarial matrices or capacity accounting.

## Dry run

```sh
python3 packed_attention/run_pod.py plan --gpu 'NVIDIA B200' --max-hours=0.325 \
  --max-gpu-price=9 --cloud=SECURE --retry-minutes=3 --setup-max-minutes=9 \
  --benchmark-arg=--suite=pearl-repro \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1 \
  --out packed_attention/runs/pearl-repro-b200
```

The command prints the plan without renting a machine. During an approved
run the second checkpoint downloads in parallel with Llama startup.
Both runs share a deadline and an independent shutdown timer. A completed
Llama phase is reused only for a retry on the same temporary pod.
