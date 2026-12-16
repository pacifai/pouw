#!/usr/bin/env bash
# Record the coverage runs on this pod: each forward pass and linear call, and
# every verdict, under several loads.
#
# Runs on the pod after setup_pod.sh. A short warm-up run compiles the kernels
# and checks that patches/0004 logs forward passes. Then, with --enforce-eager:
#   prompt-heavy  2,048-token prompts, 64-token outputs, 3 requests per second
#   decode-heavy  64 to 192-token prompts, 512 to 1,536-token outputs, 32 in flight
#   mixed         100 to 1,950-token prompts, 26 to 486-token outputs, 64 in flight
#   saturated     2,048-token prompts, 64-token outputs, 400 sent at once
# and the decode-heavy load again with CUDA graphs for decode-only batches
# (decode-heavy-graphs). vLLM's default compiled mode isn't run: it is untested
# with the fp8 plugin.
# Read the runs with python -m pouw coverage.
#
# Usage: bash scripts/record_coverage.sh
# Exit: 0 every run recorded, 1 a run failed.
set -uo pipefail
cd "$(dirname "$0")/.."

export RUNS=/root/runs
rm -rf "$RUNS"
mkdir -p "$RUNS"
failed=0

run() {
  local label=$1; shift
  echo "== $(date +%T) $label"
  if ! env LABEL="$label" SHAPES=1 STEPS=1 "$@" bash scripts/run_e2e.sh > "$RUNS-$label.log" 2>&1; then
    echo "   FAILED; the end of its log:"; tail -20 "$RUNS-$label.log"; failed=1
  fi
  grep -E "submissions:|Benchmark duration" "$RUNS-$label.log" | sed 's/^/   /'
}

echo "== $(date +%T) warm-up"
LABEL=warm-up PROMPTS=8 STEPS=1 bash scripts/run_e2e.sh > "$RUNS-warm-up.log" 2>&1 || echo "   FAILED; see $RUNS-warm-up.log"
if [ ! -s "$RUNS/warm-up/steps.jsonl" ]; then
  echo "the warm-up logged no forward passes; patches/0004 is not working"
  tail -30 "$RUNS/warm-up/vllm.log"
  exit 1
fi
rm -rf "${RUNS:?}/warm-up"

decode_heavy=(INPUT_LEN=128 OUTPUT_LEN=1024 RANGE_RATIO=0.5 IGNORE_EOS=1 PROMPTS=256 MAX_CONCURRENCY=32 WIN=2e-7)
run prompt-heavy INPUT_LEN=2048 OUTPUT_LEN=64 PROMPTS=360 RATE=3 WIN=2e-8
run decode-heavy "${decode_heavy[@]}"
run mixed INPUT_LEN=1024 OUTPUT_LEN=256 RANGE_RATIO=0.9 IGNORE_EOS=1 PROMPTS=400 MAX_CONCURRENCY=64 WIN=1e-7
run saturated INPUT_LEN=2048 OUTPUT_LEN=64 PROMPTS=400 WIN=2e-8
run decode-heavy-graphs "${decode_heavy[@]}" COMPILATION_CONFIG='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
exit "$failed"
