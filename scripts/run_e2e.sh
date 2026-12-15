#!/usr/bin/env bash
# Serve a bf16 checkpoint with the upstream fp8 plugin, connected to this
# repo's verifier, and drive it with vLLM's benchmark.
#
# Runs on the pod after setup_pod.sh. It starts the verifier on the socket the
# plugin connects to, starts vLLM with the plugin's quantization method, sends
# long prompts (the plugin only runs the noisy multiply on batches of at least
# 1,024 tokens), and then stops both.
# Logs go to $RUNS/<label>/, by default /root/pouw/runs/<label>/.
#
# Usage:
#   bash scripts/run_e2e.sh                    # noisy multiply, proofs on
#   NO_MINING=1 bash scripts/run_e2e.sh        # the plugin's fp8 weights, plain multiply
#   QUANTIZATION= bash scripts/run_e2e.sh      # vLLM alone, on the bf16 weights
#   MINER_SKIP_PROOF_SELF_CHECK=true bash scripts/run_e2e.sh   # proofs sent unchecked (patches/0005)
#   WIN=1e-8 PROMPTS=400 bash scripts/run_e2e.sh
#   RECORD=1 ATTRIBUTE=1 SHAPES=1 RATE=3 bash scripts/run_e2e.sh
#
# RECORD=1 saves every job and proof for the session file, ATTRIBUTE=1
# turns on GPU attribution on both sides, SHAPES=1 logs every linear call's
# shape and outcome (patches/0003), STEPS=1 logs every forward pass and copies the model's
# config.json (patches/0004), and RATE sets requests per second (default: all
# at once). MAX_CONCURRENCY caps requests in flight, RANGE_RATIO varies prompt
# and output lengths by up to that fraction, and IGNORE_EOS=1 makes every
# output its full length. COMPILATION_CONFIG replaces --enforce-eager with
# that vLLM compilation config, to run with CUDA graphs. RELAY=1 puts the cheat relay between the plugin and the verifier,
# with RELAY_ARGS passed to it. MAX_AGE sets the oldest job a proof may use,
# in seconds, for both the verifier and the relay. VERIFY_WEIGHTS sets the checkpoint the
# verifier declares, if it differs from the one vLLM serves, and CHANGED_MODEL=1
# marks vLLM's checkpoint as a changed copy of it. DESCRIPTION, both
# checkpoints, CHANGED_MODEL, and the versions of the code and the declared
# model go into run.json, which the session file reads. RUNS sets the folder
# that holds the run's folder. KEY_INTERVAL sets the seconds between new
# weights keys, TENSOR_PARALLEL the number of GPUs vLLM splits the model
# across, MAX_MODEL_LEN the longest context vLLM accepts, and DATASET a
# ShareGPT file to send in place of random prompts.
set -euo pipefail

MODEL="${MODEL:-/root/model}"
UPSTREAM=/opt/upstream
PY="$UPSTREAM/.venv/bin/python"
POUW="env PYTHONPATH=/root/pouw/src $PY -m pouw"
WIN="${WIN:-1e-8}"
PROMPTS="${PROMPTS:-200}"
INPUT_LEN="${INPUT_LEN:-2048}"
OUTPUT_LEN="${OUTPUT_LEN:-64}"
NO_MINING="${NO_MINING:-0}"
QUANTIZATION="${QUANTIZATION-pearl}"
RECORD="${RECORD:-0}"
ATTRIBUTE="${ATTRIBUTE:-0}"
SHAPES="${SHAPES:-0}"
RATE="${RATE:-inf}"
STEPS="${STEPS:-0}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-}"
RANGE_RATIO="${RANGE_RATIO:-0}"
IGNORE_EOS="${IGNORE_EOS:-0}"
COMPILATION_CONFIG="${COMPILATION_CONFIG:-}"
RELAY="${RELAY:-0}"
RELAY_ARGS="${RELAY_ARGS:-}"
MAX_AGE="${MAX_AGE:-}"
KEY_INTERVAL="${KEY_INTERVAL:-}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
DATASET="${DATASET:-}"
# Optional reproducible A/B benchmark controls; ordinary runs keep their defaults.
BENCH_SEED="${BENCH_SEED:-}"
BENCH_WARMUP_PROMPTS="${BENCH_WARMUP_PROMPTS:-0}"
BENCH_MEASURE_WINDOW="${BENCH_MEASURE_WINDOW:-0}"
BENCH_FLUSH_LOGS="${BENCH_FLUSH_LOGS:-$BENCH_MEASURE_WINDOW}"
BENCH_PERCENTILES="${BENCH_PERCENTILES:-}"
BENCH_RESULT_FILENAME="${BENCH_RESULT_FILENAME:-}"
VERIFY_WEIGHTS="${VERIFY_WEIGHTS:-$MODEL}"
CHANGED_MODEL="${CHANGED_MODEL:-0}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABEL="${LABEL:-$([ "$NO_MINING" = 1 ] && echo plain || echo noisy)-$(date +%H%M%S)}"
OUT="${RUNS:-/root/pouw/runs}/$LABEL"
SOCKET=/tmp/pearlgw.sock
mkdir -p "$OUT"
touch "$OUT/verifier.jsonl"
# record.py ships the repository without .git, so it writes the commit to .commit.
POUW_COMMIT=$(cat "$REPO/.commit" 2>/dev/null || git -C "$REPO" describe --always --dirty --abbrev=40 2>/dev/null || true)
UPSTREAM_COMMIT=$(git -C "$UPSTREAM" rev-parse HEAD 2>/dev/null || true)
# hf download --local-dir keeps the checkpoint's commit on the first line of each file's metadata.
MODEL_REVISION=$(head -1 "$VERIFY_WEIGHTS/.cache/huggingface/download/config.json.metadata" 2>/dev/null || true)
"$PY" - "$OUT/run.json" "$REPO/patches" "${DESCRIPTION:-$LABEL}" "$MODEL" "$VERIFY_WEIGHTS" "$CHANGED_MODEL" \
  "$POUW_COMMIT" "$UPSTREAM_COMMIT" "$MODEL_REVISION" <<'PY'
import hashlib, json, pathlib, sys
out, patch_dir, description, model, declared, changed, pouw, upstream, revision = sys.argv[1:]
patches = sorted(pathlib.Path(patch_dir).glob("*.patch"))
meta = {
    "description": description,
    "model": model,
    "declared_model": declared,
    "changed_model": changed == "1",
    "pouw_commit": pouw or None,
    "upstream_commit": upstream or None,
    "patches_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in patches)).hexdigest() if patches else None,
    "declared_model_revision": revision or None,
}
pathlib.Path(out).write_text(json.dumps(meta, indent=2) + "\n")
PY
export PATH="$UPSTREAM/.venv/bin:/usr/local/cuda/bin:$PATH"

pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

echo "== verifier (win probability $WIN)"
VERIFIER_SOCKET=$([ "$RELAY" = 1 ] && echo /tmp/verifier.sock || echo "$SOCKET")
rm -f "$SOCKET" /tmp/verifier.sock  # a socket file left by an earlier run would look ready
echo "win_probability = $WIN" > "$OUT/settings.toml"
if [ -n "$MAX_AGE" ]; then echo "max_job_age_s = $MAX_AGE" >> "$OUT/settings.toml"; fi
if [ "$ATTRIBUTE" = 1 ]; then echo "attribute_gpus = true" >> "$OUT/settings.toml"; fi
if [ -n "$KEY_INTERVAL" ]; then echo "weights_key_interval_s = $KEY_INTERVAL" >> "$OUT/settings.toml"; fi
echo "tensor_parallel = $TENSOR_PARALLEL" >> "$OUT/settings.toml"
verifier_args=()
[ "$RECORD" = 1 ] && verifier_args+=(--record "$OUT/recording.jsonl")
$POUW verify --socket "$VERIFIER_SOCKET" --weights "$VERIFY_WEIGHTS"/*.safetensors --settings "$OUT/settings.toml" \
  --log "$OUT/verifier.jsonl" "${verifier_args[@]}" > "$OUT/verifier.out" 2>&1 &
pids+=($!)
verifier_pid=$!
for _ in $(seq 1 600); do
  grep -q "^listening" "$OUT/verifier.out" 2>/dev/null && break
  kill -0 "$verifier_pid" 2>/dev/null || break
  sleep 1
done
grep -q "^listening" "$OUT/verifier.out" || { echo "verifier never started listening"; tail "$OUT/verifier.out"; exit 1; }
head -2 "$OUT/verifier.out"
if [ "$RELAY" = 1 ]; then
  echo "== cheat relay"
  # shellcheck disable=SC2086  # RELAY_ARGS is a list of flags
  $POUW relay --listen "$SOCKET" --verifier "$VERIFIER_SOCKET" --weights "$VERIFY_WEIGHTS"/*.safetensors \
    --log "$OUT/cheats.jsonl" --settings "$OUT/settings.toml" $RELAY_ARGS > "$OUT/relay.out" 2>&1 &
  pids+=($!)
  relay_pid=$!
  for _ in $(seq 1 60); do
    grep -q "^listening" "$OUT/relay.out" 2>/dev/null && break
    kill -0 "$relay_pid" 2>/dev/null || break
    sleep 1
  done
  grep -q "^listening" "$OUT/relay.out" || { echo "relay never started listening"; tail "$OUT/relay.out"; exit 1; }
fi

[ "$STEPS" = 1 ] && cp "$MODEL/config.json" "$OUT/config.json"
eager_args=(--enforce-eager)
[ -n "$COMPILATION_CONFIG" ] && eager_args=(--compilation-config "$COMPILATION_CONFIG")
[ -n "$QUANTIZATION" ] && eager_args+=(--quantization "$QUANTIZATION")
echo "== vLLM (MINER_NO_MINING=$NO_MINING, ${eager_args[*]})"
MINER_NO_MINING=$([ "$NO_MINING" = 1 ] && echo true || echo false) \
  PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" \
  MINER_SEND_GPU_ID=$([ "$ATTRIBUTE" = 1 ] && echo true || echo false) \
  MINER_LOG_GEMM_SHAPES=$([ "$SHAPES" = 1 ] && echo "$OUT/gemm_shapes.jsonl" || true) \
  MINER_LOG_STEPS=$([ "$STEPS" = 1 ] && echo "$OUT/steps.jsonl" || true) \
  vllm serve "$MODEL" --port 8000 --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.85 \
  --tensor-parallel-size "$TENSOR_PARALLEL" \
  "${eager_args[@]}" > "$OUT/vllm.log" 2>&1 &
pids+=($!)
vllm_pid=$!
for _ in $(seq 1 900); do
  curl -sf localhost:8000/health >/dev/null && break
  kill -0 "$vllm_pid" 2>/dev/null || break  # vLLM exited during startup
  sleep 2
done
curl -sf localhost:8000/health >/dev/null || { echo "vLLM never became healthy"; tail -30 "$OUT/vllm.log"; exit 1; }
date +%s.%N > "$OUT/serving_since"  # proofs before this come from vLLM's warm-up

echo "== one prompt"
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d "{\"model\": \"$MODEL\", \"prompt\": \"The capital of France is\", \"max_tokens\": 12, \"temperature\": 0}" \
  | "$PY" -c 'import json,sys; print(repr(json.load(sys.stdin)["choices"][0]["text"]))'

bench_args=()
[ -z "$DATASET" ] && bench_args+=(--random-range-ratio "$RANGE_RATIO")
[ -n "$MAX_CONCURRENCY" ] && bench_args+=(--max-concurrency "$MAX_CONCURRENCY")
[ "$IGNORE_EOS" = 1 ] && bench_args+=(--ignore-eos)
[ -n "$BENCH_SEED" ] && bench_args+=(--seed "$BENCH_SEED")
[ -n "$BENCH_PERCENTILES" ] && bench_args+=(--percentile-metrics ttft,tpot,itl,e2el --metric-percentiles "$BENCH_PERCENTILES")
echo "== benchmark: $PROMPTS prompts at $RATE/s, $INPUT_LEN tokens in, $OUTPUT_LEN out, ${bench_args[*]}"
if [ -n "$DATASET" ]; then
  dataset_args=(--dataset-name sharegpt --dataset-path "$DATASET" --sharegpt-output-len "$OUTPUT_LEN")
else
  dataset_args=(--dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN")
fi
wait_for_proofs() {
  local last=-1 still=0 n
  for _ in $(seq 1 180); do
    n=$(wc -l < "$OUT/verifier.jsonl" 2>/dev/null || echo 0)
    if [ "$n" = "$last" ]; then still=$((still + 1)); else still=0; last=$n; fi
    [ "$still" -ge 20 ] && break
    sleep 1
  done
}
if [ "$BENCH_WARMUP_PROMPTS" -gt 0 ]; then
  vllm bench serve --model "$MODEL" "${dataset_args[@]}" --num-prompts "$BENCH_WARMUP_PROMPTS" \
    --request-rate "$RATE" "${bench_args[@]}" > "$OUT/bench_warmup.log" 2>&1
  wait_for_proofs
fi
result_args=()
[ -n "$BENCH_RESULT_FILENAME" ] && result_args+=(--result-filename "$BENCH_RESULT_FILENAME")
if [ "$BENCH_MEASURE_WINDOW" = 1 ]; then
  date +%s.%N > "$OUT/measurement_start"
  cp "$OUT/measurement_start" "$OUT/serving_since"
fi
vllm bench serve --model "$MODEL" "${dataset_args[@]}" --num-prompts "$PROMPTS" --request-rate "$RATE" \
  "${bench_args[@]}" --save-result --result-dir "$OUT" "${result_args[@]}" > "$OUT/bench.log" 2>&1
if [ "$BENCH_MEASURE_WINDOW" = 1 ]; then date +%s.%N > "$OUT/measurement_end"; fi
if [ "$BENCH_FLUSH_LOGS" = 1 ]; then
  # Both upstream loggers retain rows until another forward triggers a flush.
  # Keep this tiny, non-mining request outside the measured workload/window.
  PYTHONPATH="$REPO/scripts${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$MODEL" "$OUT/flush_logs.json" <<'PY_FLUSH'
import sys
from pathlib import Path
from benchmark_serving_ab import flush_log_buffers

flush_log_buffers(sys.argv[1], Path(sys.argv[2]))
PY_FLUSH
fi
grep -E "Successful requests|Benchmark duration|throughput" "$OUT/bench.log" || tail -20 "$OUT/bench.log"

# Let proofs from the last batches arrive and get checked: wait until the
# verifier's log stops growing for 20 s, up to 3 minutes.
wait_for_proofs
if [ "$BENCH_MEASURE_WINDOW" = 1 ]; then date +%s.%N > "$OUT/drain_end"; fi
echo "== verifier log"
$POUW summarize "$OUT/verifier.jsonl"
echo "exception lines in vllm.log: $(grep -ciE "traceback|exception" "$OUT/vllm.log" || true)"
