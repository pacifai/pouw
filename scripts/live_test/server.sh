#!/usr/bin/env bash
# Serve Llama 3.1 8B in one configuration on one GPU under a beacon's keys, run its loads, stop it, and check the openings.
# Usage: server.sh <configuration> <output folder> <port> <load>...
#   bf16     vLLM without the plugin
#   plain    the plugin's 8-bit weights without noise, and the output layer in bf16
#   noise    noise on every layer and the output layer, and nothing else
#   hashes   the same, and every tile's hash written
#   commit   the same, and a committer beside it that commits under every key and opens the picks
# GPU_GB is the committer's buffer on the GPU, KV_GB the room for requests, HOST_GB and OPENERS the committer's on the host.
# KEEP_ONE_IN=10 keeps the openings of one commitment in ten, and CHECK_LATER=1 leaves the check of them to check.sh.
# COPY_ALL=1 has it copy every activation at once, and not only those of picked multiplications.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/paths.sh"
CONFIG=$1 OUT=$2 PORT=$3; shift 3
mkdir -p "$OUT"; cp "$MODEL/config.json" "$OUT/"
SOCKET="/tmp/pouw-${SLURM_JOB_ID:-0}-$PORT.sock"
pids=()
stop() {  # As Ctrl-C does, and harder if it is still there a minute and a half later.
  local p signal
  for p in "${pids[@]}"; do for signal in INT TERM KILL; do
    kill "-$signal" "$p" 2>/dev/null || break
    for _ in $(seq "${PATIENCE:-90}"); do kill -0 "$p" 2>/dev/null || break 2; sleep 1; done
  done; done
  wait 2>/dev/null || true
  rm -f "$SOCKET"
}
trap stop EXIT

# A pass waits about ten seconds for its key's commitment and its picks, and generation alone fills 7 GB a second. That is
# more than an H200 has left over, so there everything goes to the host at once, which can pin its memory.
# Two thirds of the memory there are for passes, and 11 seconds of them take 77 GB.
[ -z "${COMPARE:-}" ] || export COPY_ALL=1 HOST_GB=140

type=$(python -c "import torch; print({9: 'H100', 10: 'B200'}[torch.cuda.get_device_capability()[0]])")
printf 'gpu_type = "%s"\na_interval_s = %s\nw_interval_s = %s\nmax_key_age_s = %s\n' "$type" "${A_INTERVAL_S:-5.0}" \
  "${W_INTERVAL_S:-300}" "${MAX_KEY_AGE_S:-15.0}" > "$OUT/settings.toml"
python -m pouw beacon --key "$OUT/beacon.key" --settings "$OUT/settings.toml" --socket "$SOCKET" > "$OUT/beacon.log" 2>&1 &
beacon=$!; pids=("$beacon")
until grep -q ^listening "$OUT/beacon.log"; do kill -0 "$beacon" || exit 1; sleep 0.5; done

quant=(--quantization pearl) sizes=1,2,4,8,16,32,64,128,256,384,512,768,1024,2048,3072,4096
export MINER_RPC_SOCKET_PATH="$SOCKET" MINER_NO_MINING=false MINER_DENSE_MIN_ROWS=1 MINER_DENSE_MAX_ROWS=4096 PEARL_NOISY_OUTPUT_LAYER=1
case $CONFIG in
  bf16) export VLLM_PLUGINS=none; quant=() ;;
  plain) export MINER_NO_MINING=true PEARL_NOISY_OUTPUT_LAYER=0 ;;
  noise) ;;
  hashes) export MINER_WRITE_TILE_HASHES=1 ;;
  commit) export MINER_WRITE_TILE_HASHES=1 MINER_FEED_LAUNCHES=pouw.gpu_feed:start POUW_COMMIT_GPU_GB="${GPU_GB:-20}"
    POUW_COMMIT="$(printf '%q ' --weights "$MODEL"/*.safetensors --settings "$OUT/settings.toml" --socket "$SOCKET" \
      --host-memory-gb "${HOST_GB:-40}" --openers "${OPENERS:-8}" --wait-s "${WAIT_S:-1.5}" ${COPY_ALL:+--copy-all} \
      --transcript "$OUT/transcript.jsonl" --keep-openings-of-one-in "${KEEP_ONE_IN:-1}" --log "$OUT/commitments.jsonl")"
    export POUW_COMMIT ;;
  *) echo "unknown configuration $CONFIG" >&2; exit 2 ;;
esac
flags=(--max-num-batched-tokens 4096 --port "$PORT" --max-model-len 8192 --gpu-memory-utilization 0.9
  --kv-cache-memory-bytes "$(( ${KV_GB:-20} * 1000000000 ))"
  --compilation-config "{\"cudagraph_capture_sizes\": [$sizes], \"max_cudagraph_capture_size\": 4096}")
[ -z "${ATTENTION:-}" ] || flags+=(--attention-backend "$ATTENTION")
{ echo "$CONFIG"; git -C "$POUW" rev-parse HEAD; echo "${quant[*]} ${flags[*]}"; nproc
  env | grep -E '^(MINER_|PEARL_|VLLM_|POUW_|CUDA_VISIBLE)'
  nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm,power.limit,temperature.gpu --format=csv; } > "$OUT/setup.txt"

# The last server's workers can hold the GPU for a few seconds after it exits.
used() { nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1; }
for _ in $(seq 60); do [ "$(used)" -ge 4000 ] || break; sleep 2; done
[ "$(used)" -lt 4000 ] || { echo "$CONFIG: $(used) MiB still in use on this GPU" >&2; exit 1; }
date +%s.%N > "$OUT/started"
vllm serve "$MODEL" "${quant[@]}" "${flags[@]}" > "$OUT/vllm.log" 2>&1 &
server=$!; pids=("$server" "$beacon")
until curl -sf -o /dev/null "localhost:$PORT/health"; do
  kill -0 "$server" 2>/dev/null || { echo "$CONFIG stopped while starting; see $OUT/vllm.log" >&2; exit 1; }
  sleep 2
done
date +%s.%N > "$OUT/ready"

# The server serves on without noise or without its committer, and then its speed says nothing. So each load needs both.
fail() { echo "$CONFIG FAILED: $1; see $OUT/vllm.log" >&2; exit 1; }
committer() { pgrep -f "pouw commit .*$SOCKET" > /dev/null; }
healthy() {
  case $CONFIG in bf16|plain) return ;; esac
  ! grep -m3 -E "mining disabled|failed to compile|publication failed" "$OUT/vllm.log" | cut -c1-400 >&2 || fail "a layer runs without noise"
  [ "$CONFIG" = commit ] || return 0
  ! grep -m1 "The committer stopped" "$OUT/vllm.log" >&2 || fail "its committer died"
  committer || fail "no committer runs"
}
healthy
if [ "$CONFIG" = commit ]; then  # It writes its first line once it has its memory and its openers.
  for _ in $(seq 60); do [ ! -s "$OUT/commitments.jsonl" ] || break; sleep 2; done
  [ -s "$OUT/commitments.jsonl" ] || fail "the committer never started"
fi
caught_up() { python "$HERE/tally.py" --wait "$OUT/commitments.jsonl" 150 || echo "$CONFIG: $1 wasn't all opened in time" >&2; }
[ "$CONFIG" != commit ] || caught_up "the warm-up"
for load in "$@"; do
  # name:   input output variation concurrency requests, then other options. Figure 3's loads, or with a number after it
  # the chat load at that many requests at once. Each runs for a minute or more, so that a dozen keys pass.
  case $load in
    full)   set -- 2048 64 0 400 2400 ;;
    mixed)  set -- 1024 256 0.9 64 1200 --ignore-eos ;;
    chat)   set -- 512 256 0.9 48 1500 ;;
    generation) set -- 128 1024 0.5 32 256 --ignore-eos ;;
    chat-*) set -- 512 256 0.9 "${load#chat-}" "$(( ${load#chat-} * 20 + 200 ))" ;;
    smoke)  set -- 512 128 0.5 16 200 ;;
    *) echo "unknown load $load" >&2; exit 2 ;;
  esac
  mkdir -p "$OUT/$load"
  date +%s.%N > "$OUT/$load/since"
  vllm bench serve --model "$MODEL" --port "$PORT" --dataset-name random --random-input-len "$1" \
    --random-output-len "$2" --random-range-ratio "$3" --max-concurrency "$4" --num-prompts "$5" "${@:6}" \
    --seed 0 --percentile-metrics ttft,tpot,itl --metric-percentiles 50,90,99 --save-result --result-dir "$OUT/$load" \
    --result-filename bench.json > "$OUT/$load/bench.log" 2>&1 || { echo "$CONFIG $load failed" >&2; tail -5 "$OUT/$load/bench.log" >&2; }
  date +%s.%N > "$OUT/$load/until"
  [ -s "$OUT/$load/bench.json" ] || fail "the $load load gave no result"
  # What the GPU still holds has to be opened before the server stops, or the next load begins.
  [ "$CONFIG" != commit ] || caught_up "$load"
  healthy
  [ "$CONFIG" != commit ] || grep -q '"commitments"' "$OUT/commitments.jsonl" || fail "nothing was committed under $load"
done
stop; trap - EXIT
[ "$CONFIG" = commit ] || exit 0
for _ in $(seq 60); do pgrep -f "$SOCKET" > /dev/null || break; sleep 1; done
[ -s "$OUT/transcript.jsonl" ] || fail "there is no transcript"
[ -z "${CHECK_LATER:-}" ] || { python "$HERE/tally.py" "$OUT" > "$OUT/tables.txt"; exit 0; }
key=$(sed -n 's/^public key: //p' "$OUT/beacon.log")
date +%s.%N > "$OUT/check-since"
python -m pouw check-transcripts "$OUT/transcript.jsonl" --weights "$MODEL"/*.safetensors --settings "$OUT/settings.toml" \
  --beacon-key "$key" --log "$OUT/verdicts.jsonl" > /dev/null 2> "$OUT/check.log" || { tail -3 "$OUT/check.log" >&2; fail "the check of the transcript stopped"; }
date +%s.%N > "$OUT/check-until"
python "$HERE/tally.py" "$OUT" | tee "$OUT/tables.txt"
grep -q '"accepted": true.*"tile": [0-9]' "$OUT/verdicts.jsonl" || fail "no opening was accepted"
[ -n "${KEEP_TRANSCRIPT:-}" ] || rm -f "$OUT/transcript.jsonl"
