#!/usr/bin/env bash
# The full live test, on every GPU of the job, up to six. Each GPU works through its own list of servers until too little
# time is left for one more.
#   lists 0 to 3   the five configurations under four loads, in different orders, so that a comparison stays on one GPU
#   list 4         the chat load from 16 to 256 requests at once: where does the committer fall behind?
#   list 5         everything copied at once, faster keys, and weights keys that expire during the run
# With fewer GPUs, it takes the lists in the order of ORDER.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/paths.sh"; source "$HERE/gpus.sh"
RUN="${RUN:-$BASE/results/live-$(date +%m%d-%H%M)-${SLURM_JOB_ID:-0}}"; mkdir -p "$RUN"
# It goes on with the GPUs that start within a few minutes, and waits an hour for a first one.
ready_gpus "${GPU_WAIT_S:-300}" || ready_gpus $(( ${GPU_WAIT_S:-300} * 11 )) 1 || { echo "FAILED: no GPU of this job starts"; exit 1; }
gpus=("${READY[@]}")
# The longest that a server has taken, with its loads and its check, and what the tables need at the end.
SERVER_S="${SERVER_S:-1500}" END_S=300
left() { echo $(( ${SLURM_JOB_END_TIME:-$(( $(date +%s) + 100000 ))} - $(date +%s) - END_S )); }
FOUR="generation chat mixed full"
SWEEP="chat-16 chat-32 chat-64 chat-96 chat-128 chat-192 chat-256"
lists=(
  "bf16 plain noise hashes commit" "commit hashes noise plain bf16" "noise commit bf16 hashes plain" "hashes bf16 commit plain noise"
  "commit:sweep hashes:sweep commit:sweep hashes:sweep" "commit:copy-all commit:fast-keys commit:short-weights-keys hashes:short-weights-keys commit hashes"
)
ORDER=(0 4 5 1 2 3)
cores() { python -c "import os; c = sorted(os.sched_getaffinity(0)); n = len(c) // $2; print(','.join(map(str, c[$1 * n:($1 + 1) * n])))"; }
work() {
  local slot=$1 round=0 item config kind loads folder
  while :; do for item in ${lists[${ORDER[$slot]}]}; do
    [ "$(left)" -gt "$SERVER_S" ] || return 0
    config=${item%%:*} kind=${item#"$config"} loads=$FOUR
    folder="$RUN/gpu$slot-round$round${kind/:/-}/$config"
    case $kind in
      :sweep) loads=$SWEEP ;;
      :fast-keys) export A_INTERVAL_S=2.5 ;;
      :copy-all) export COPY_ALL=1; loads=generation ;;
      :short-weights-keys) export W_INTERVAL_S=30 ;;  # Each expires after four of these.
    esac
    timeout -k 60 "$(( $(left) ))" bash "$HERE/server.sh" "$config" "$folder" "$((PORT0 + slot))" $loads \
      || echo "$(date +%T) $folder failed" | tee -a "$RUN/failed.txt"
    unset A_INTERVAL_S W_INTERVAL_S COPY_ALL
  done; round=$((round + 1)); done
}
PORT0=$((20000 + RANDOM % 300 * 100))
export HOST_GB="${HOST_GB:-60}" OPENERS="${OPENERS:-12}" KV_GB="${KV_GB:-40}" GPU_GB="${GPU_GB:-180}"
count=$(( ${#gpus[@]} < ${#lists[@]} ? ${#gpus[@]} : ${#lists[@]} ))
{ date; nvidia-smi conf-compute -f; nvidia-smi --query-gpu=index,name,driver_version,clocks.max.sm,power.limit --format=csv
  nproc; free -g | sed -n 2p; } > "$RUN/node.txt" 2>&1
for slot in $(seq 0 $((count - 1))); do
  ( export CUDA_VISIBLE_DEVICES="${gpus[$slot]}"; cores=$(cores "$slot" "$count"); taskset -pc "$cores" "$BASHPID" > /dev/null
    work "$slot" ) > "$RUN/gpu$slot.log" 2>&1 &
done
wait
python "$HERE/tally.py" "$RUN" | tee "$RUN/tables.txt"
echo "results: $RUN"
[ ! -f "$RUN/failed.txt" ] || { echo; echo "Failed:"; cat "$RUN/failed.txt"; exit 1; }
