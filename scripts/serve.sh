#!/usr/bin/env bash
# Serve the model with noisy multiplications on a GPU, under a beacon's keys,
# and measure how much of its work they cover.
#
# Runs on the pod after setup_pod.sh. It starts the beacon on the socket that
# the plugin asks for keys, starts vLLM with the plugin, sends random prompts
# with vLLM's benchmark, prints the coverage, and stops both. Logs go to
# runs/<label>/.
#
# A committer beside the server (src/pouw/committer.py) commits to every tile
# and writes the commitments and openings to runs/<label>/transcript.jsonl.
#
# Usage:
#   bash scripts/serve.sh
#   NOISE=0 bash scripts/serve.sh               # the same fp8 weights without noise, to compare speed
#   MIN_ROWS=2048 MAX_ROWS=4096 OUTPUT_LAYER=0 HASHES=0 bash scripts/serve.sh   # noise where upstream's plugin adds it by itself
#   LOG_STEPS=0 bash scripts/serve.sh           # without the log that gives the coverage, for a timing run
#   COMMIT=0 bash scripts/serve.sh              # without commitments
#   GPU_GB=30 bash scripts/serve.sh             # more memory on the GPU for what a pass leaves until its picks are copied
#   HOST_GB=50 OPENERS=16 bash scripts/serve.sh # more host memory for hashes and picked activations, and more processes
#   PROMPTS=400 INPUT_LEN=512 OUTPUT_LEN=512 RATE=3 bash scripts/serve.sh
#   CONFIG=runs/my.toml bash scripts/serve.sh   # another config file than pouw.toml
set -euo pipefail

MODEL="${MODEL:-/root/model}"
VENV="${VENV:-/opt/upstream/.venv}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$REPO/pouw.toml}"
NOISE="${NOISE:-1}"
HASHES="${HASHES:-$NOISE}"
COMMIT="${COMMIT:-$HASHES}"
OUTPUT_LAYER="${OUTPUT_LAYER:-1}"
LOG_STEPS="${LOG_STEPS:-1}"
# The plugin adds noise only inside vLLM's CUDA graphs. vLLM records none above 512 rows on an H100 unless told to.
BATCH_SIZES="${BATCH_SIZES:-1,2,4,8,16,32,64,128,256,384,512,768,1024,2048,3072,4096,6144,8192}"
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

[ "$LOG_STEPS" = 1 ] && export MINER_LOG_STEPS="$OUT/steps.jsonl"
if [ "$COMMIT" = 1 ]; then
  export MINER_FEED_LAUNCHES=pouw.gpu_feed:start POUW_COMMIT_GPU_GB="${GPU_GB:-20}"
  POUW_COMMIT="$(printf '%q ' --weights "$MODEL"/*.safetensors --settings "$CONFIG" \
    --host-memory-gb "${HOST_GB:-20}" --openers "${OPENERS:-4}" \
    --transcript "$OUT/transcript.jsonl" --log "$OUT/commitments.jsonl")"
  export POUW_COMMIT
fi
MINER_NO_MINING=$([ "$NOISE" = 1 ] && echo false || echo true) \
  MINER_DENSE_MIN_ROWS="${MIN_ROWS:-1}" MINER_DENSE_MAX_ROWS="${MAX_ROWS:-8192}" MINER_WRITE_TILE_HASHES="$HASHES" \
  PEARL_NOISY_OUTPUT_LAYER="$OUTPUT_LAYER" \
  vllm serve "$MODEL" --quantization pearl --port "$PORT" --max-model-len 8192 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization "${GPU_SHARE:-0.85}" --compilation-config "{\"cudagraph_capture_sizes\": [$BATCH_SIZES]}" \
  --tensor-parallel-size "$(python -m pouw settings tensor_parallel --settings "$CONFIG")" \
  > "$OUT/vllm.log" 2>&1 &
pids+=($!)
wait_for $! curl -sf -o /dev/null "localhost:$PORT/health"
date +%s.%N > "$OUT/serving_since"  # the work before this is vLLM's warm-up

vllm bench serve --model "$MODEL" --port "$PORT" --dataset-name random --random-input-len "${INPUT_LEN:-2048}" \
  --random-output-len "${OUTPUT_LEN:-64}" --num-prompts "${PROMPTS:-200}" --request-rate "${RATE:-inf}" \
  --save-result --result-dir "$OUT" | tee "$OUT/bench.log"

# The plugin writes the end of its logs when vLLM stops.
kill "${pids[1]}"
wait "${pids[1]}" || true
[ "$LOG_STEPS" = 0 ] || python -m pouw coverage "$OUT"
if [ "$COMMIT" = 1 ]; then
  echo "opening the last commitments' picks"
  while pgrep -f -- "-m pouw commit --memory" >/dev/null; do sleep 1; done
  echo "check them with: python -m pouw check-transcripts $OUT/transcript.jsonl --weights $MODEL/*.safetensors" \
    "--settings $CONFIG --beacon-key $(sed -n 's/^public key: //p' "$OUT/beacon.log") --log $OUT/verdicts.jsonl"
fi
