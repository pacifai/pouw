#!/usr/bin/env bash
# Serve the model with noisy multiplications on a GPU, under a beacon's keys,
# and measure how much of its work they cover.
#
# Runs on the pod after setup_pod.sh. It starts the beacon on the socket that
# the plugin asks for keys, starts vLLM with the plugin, sends random prompts
# with vLLM's benchmark, prints the coverage, and stops both. Logs go to
# runs/<label>/.
#
# Nothing here commits to the tiles: the script that builds commitments from
# the hashes the GPU writes is not in this repository yet (NEXT_STEPS.md).
#
# Usage:
#   bash scripts/serve.sh                       # vLLM's eager mode, whose log gives the coverage
#   GRAPHS=1 bash scripts/serve.sh              # vLLM's CUDA graphs, its default mode
#   NOISE=0 bash scripts/serve.sh               # the same fp8 weights without noise, to compare speed
#   PROMPTS=400 INPUT_LEN=512 OUTPUT_LEN=512 RATE=3 bash scripts/serve.sh
#   CONFIG=runs/my.toml bash scripts/serve.sh   # another config file than pouw.toml
set -euo pipefail

MODEL="${MODEL:-/root/model}"
VENV="${VENV:-/opt/upstream/.venv}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$REPO/pouw.toml}"
GRAPHS="${GRAPHS:-0}"
NOISE="${NOISE:-1}"
OUT="$REPO/runs/${LABEL:-$(date +%Y%m%d-%H%M%S)}"
PORT="${PORT:-8000}"
export PATH="$VENV/bin:/usr/local/cuda/bin:$PATH" PYTHONPATH="$REPO/src"

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; wait' EXIT

# Runs the rest of its arguments every second until they succeed, or fails when process $1 is gone.
wait_for() {
  local pid=$1
  shift
  until "$@"; do
    kill -0 "$pid" 2>/dev/null || { echo "stopped while starting up; see $OUT" >&2; return 1; }
    sleep 1
  done
}

mkdir -p "$OUT"
cp "$CONFIG" "$OUT/pouw.toml"
cp "$MODEL/config.json" "$OUT/config.json"

python -m pouw beacon --key "$REPO/runs/beacon.key" --settings "$CONFIG" > "$OUT/beacon.log" 2>&1 &
pids+=($!)
wait_for $! grep -q "^listening" "$OUT/beacon.log"

mode=(--enforce-eager)
[ "$GRAPHS" = 1 ] && mode=()
[ "$NOISE" = 1 ] && export MINER_WRITE_TILE_HASHES=1 MINER_GRAPH_REPLAY=1
[ "$NOISE" = 1 ] && [ "$GRAPHS" = 1 ] && export MINER_NOISE_IN_VLLM_GRAPHS=1
MINER_NO_MINING=$([ "$NOISE" = 1 ] && echo false || echo true) \
  PEARL_MIN_MINING_TOKENS="${MIN_ROWS:-4}" PEARL_M_BUCKETS="${BATCH_SIZES:-64,128,256,512,1024,2048,4096,8192}" \
  MINER_LOG_GEMM_SHAPES="$OUT/gemm_shapes.jsonl" MINER_LOG_STEPS="$OUT/steps.jsonl" \
  vllm serve "$MODEL" --quantization pearl --port "$PORT" --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --tensor-parallel-size "$(python -m pouw settings tensor_parallel --settings "$CONFIG")" \
  "${mode[@]}" > "$OUT/vllm.log" 2>&1 &
pids+=($!)
wait_for $! curl -sf -o /dev/null "localhost:$PORT/health"
date +%s.%N > "$OUT/serving_since"  # the work before this is vLLM's warm-up

vllm bench serve --model "$MODEL" --port "$PORT" --dataset-name random --random-input-len "${INPUT_LEN:-2048}" \
  --random-output-len "${OUTPUT_LEN:-64}" --num-prompts "${PROMPTS:-200}" --request-rate "${RATE:-inf}" \
  --save-result --result-dir "$OUT" | tee "$OUT/bench.log"

# The plugin writes the end of its logs when vLLM stops.
kill "${pids[1]}"
wait "${pids[1]}" || true
python -m pouw coverage "$OUT"
