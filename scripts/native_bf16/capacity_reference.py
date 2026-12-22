"""Logical matrix throughput from prior BF16 measurements. No device measurements."""

import json

from attested_plan import LONG, SHORT_BATCHES, Plan

# The A control in HOPPER_RESULTS.md and the BF16 control in the long reference.
SHORT_MS = (119.59, 115.90, 167.15, 172.96, 200.64)
LONG_MS = 23777.0
SXM_DENSE_BF16_TFLOPS = 989.4


def reference(shape, elapsed_ms):
    plan = Plan(*shape)
    total = sum(plan.expected.values())
    rate = (2 * total) / (elapsed_ms * 1e9)
    return dict(
        workload=shape,
        steps=len(plan.steps),
        schedule_sha256=plan.schedule_sha256,
        expected_logical_macs=plan.expected,
        total_logical_macs=total,
        historical_native_ms=elapsed_ms,
        logical_tflops=rate,
        fraction_of_dense_sxm_peak=rate / SXM_DENSE_BF16_TFLOPS,
    )


def main():
    short = [reference((b, 128, 9), ms) for b, ms in zip(SHORT_BATCHES, SHORT_MS, strict=True)]
    print(
        json.dumps(
            dict(source="historical BF16 controls without attestation", short=short, long=reference(LONG, LONG_MS)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
