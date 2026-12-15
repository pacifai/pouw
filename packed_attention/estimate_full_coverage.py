"""Estimate full-coverage Llama 3.1 8B costs. No GPU or third-party packages needed.

Run python3 -m packed_attention.estimate_full_coverage to emit JSON. Paths are relative to the
workspace. When run without traces, the shape calculations still work.
"""

import json
import statistics
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
SLOTS = RUNS / "20261206-032232/runs/benchmark-ab"
MAIN = RUNS / "approved-ab/merged"
LAYERS, HEADS, KV_HEADS, D = 32, 32, 8, 128
HIDDEN, FF, VOCAB = 4096, 14336, 128256
LINEAR = LAYERS * HIDDEN * ((HEADS + 2 * KV_HEADS) * D + HEADS * D + 3 * FF)
HEAD = VOCAB * HIDDEN
PAIR = 2 * LAYERS * HEADS * D
DENSE_BUCKETS = (64, 256, 1024, 2048, 4096, 8192)
ORIGINAL_BUCKETS = (2048, 4096, 6144, 8192)
HEAD_BUCKETS = (64, 256, 1024)
CALLS = 2 * LAYERS * KV_HEADS


def bucket(x, sizes):
    return next(n for n in sizes if n >= x)


def up(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple


def attention(q, length):
    """One request across all layers, following attention_reference.plan_attention."""
    assert 0 < q <= min(length, 2048) and length <= 8192
    m = up(q * (HEADS // KV_HEADS), 64)
    qk = m * up(length, 64) * max(1024, up(D, 512))
    pv = m * up(D, 64) * max(1024, up(length, 512))
    return (qk + pv) * KV_HEADS * LAYERS


def shape(prompt, outputs, batch):
    # First output comes from prefill. Model whole uncached prompts, then
    # a fixed number of active sequences in each decode step.
    prefill_batch = min(batch, 8192 // prompt)
    tokens = prompt + outputs - 1
    dense = LINEAR * tokens
    head = HEAD * outputs
    att = PAIR * (tokens * (tokens + 1) // 2)
    planned_dense = LINEAR * (
        bucket(prompt * prefill_batch, DENSE_BUCKETS) / prefill_batch
        + (outputs - 1) * bucket(batch, DENSE_BUCKETS) / batch
    )
    planned_head = HEAD * (
        bucket(prefill_batch, HEAD_BUCKETS) / prefill_batch + (outputs - 1) * bucket(batch, HEAD_BUCKETS) / batch
    )
    planned_att = attention(prompt, prompt) + sum(attention(1, x) for x in range(prompt + 1, tokens + 1))
    base = dense + head + att
    total = planned_dense + planned_head + planned_att
    return dict(
        input_tokens=prompt,
        outputs=outputs,
        prefill_batch=prefill_batch,
        decode_batch=batch,
        useful_macs=dict(dense=dense, head=head, attention=att, total=base),
        planned_macs=dict(dense=planned_dense, head=planned_head, attention=planned_att, total=total),
        planned_over_useful=total / base,
        attention_over_useful_attention=planned_att / att,
        attention_calls=CALLS * outputs,
    )


def trace(path):
    # The start/end files bracket the benchmark command including its probe.
    # Host launch counts describe the log window. Duration below is client-only.
    lo, hi = [float((path / name).read_text()) for name in ("measurement_start", "measurement_end")]
    bench = json.loads((path / "benchmark.json").read_text())
    steps = [s for s in map(json.loads, (path / "steps.jsonl").read_text().splitlines()) if lo <= s["time"] <= hi]
    n = bench["completed"]
    assert n in (200, 1000) and not bench["failed"]
    assert (bench["total_input_tokens"], bench["total_output_tokens"]) == (2048 * n, 64 * n)
    # Each scheduled request consumes one QK and one PV per KV head/layer
    # for a query chunk <= 2048. Additional chunks increase the count.
    presentations = sum(s["reqs"] for s in steps)
    calls = presentations * CALLS
    real_rows = sum(s["tokens"] for s in steps)

    def padded_ratio(sizes):
        return sum(bucket(s["tokens"], sizes) for s in steps) / real_rows

    return dict(
        arm=path.name,
        client_seconds=bench["duration"],
        requests=n,
        client_ms_per_request=1000 * bench["duration"] / n,
        logged_steps=len(steps),
        logged_request_steps=presentations,
        dense_macs_ratio_with_original_buckets=padded_ratio(ORIGINAL_BUCKETS),
        dense_macs_ratio_with_proposed_buckets=padded_ratio(DENSE_BUCKETS),
        projected_attention_calls_for_log_window=calls,
        grouped_calls_if_two_per_layer_per_step=2 * LAYERS * len(steps),
        possible_dispatch_reduction=calls / (2 * LAYERS * len(steps)),
    )


def estimate():
    # No averaging across hardware sessions. PR 11 published single runs.
    data = dict(
        scope="H100, dynamic wins. Timing examples exclude extra capacity accounting.",
        buckets=dict(original=ORIGINAL_BUCKETS, proposed=DENSE_BUCKETS, lm_head=HEAD_BUCKETS),
        sources=[
            "https://github.com/pacifai/pouw/blob/e8608347e7aa06ba2ef588348d3db46c86637e6c/README.md#L289-L391",
            "src/pouw/upstream/attention_reference.py",
            "src/pouw/upstream/attention_dynamic.py",
        ],
        caveats=[
            "Shape estimates count GEMM MACs before noise, correction, commitments, copies or synchronization.",
            "Serial call costs are scenarios. Dynamic attention has no measured GPU timings.",
            "Shape scenarios use the proposed small buckets. Trace padding ratios keep the old schedule fixed.",
            "Dense linear extrapolations hold the observed slope constant. They exclude the attention redesign.",
            "Log counts can include probes and cache effects. Client timings use benchmark.json separately.",
        ],
        pr11=dict(
            eager_400_prompt_plain_s=17.6,
            linear_extrapolation=[
                dict(coverage=f, measured_s=t, extrapolated_time_ratio=1 + (t / 17.6 - 1) / f)
                for f, t in [(0.56, 37.7), (0.57, 45.6)]
            ],
            graph_trial_time_ratio_at_95pct=21.8 / 12.1,
            mixed_time_ratio_at_79pct=176.9 / 37.6,
        ),
        shapes=[shape(2048, out, b) for out in (1, 64, 1024) for b in (1, 8, 32, 64)],
        attention_only_serial_cost_2048_in_64_out=[
            dict(microseconds_per_call=us, seconds_per_request=us * CALLS * 64 / 1e6)
            for us in (1, 4, 10, 100, 500, 1000)
        ],
    )
    if SLOTS.exists():
        logs = [trace(p) for p in sorted(SLOTS.glob("poll-slots-saturated-*"))]
        assert len(logs) == 8
        base = statistics.mean(t["client_ms_per_request"] for t in logs if t["arm"].endswith("-full"))
        data["prior_partial_coverage"] = dict(
            arms=logs,
            mean_native_8_ms_per_request=base,
            us_per_serial_call_to_equal_entire_prior_time=base * 1000 / (CALLS * 64),
        )
    if MAIN.exists():
        data["earlier_session_first_baselines"] = [trace(p) for p in sorted(MAIN.glob("compact-*-r1-full"))]
    return data


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2))
