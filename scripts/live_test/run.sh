#!/usr/bin/env bash
# The full live test, on every GPU of the job, up to six. Each GPU works through its own list of servers until too little
# time is left for one more.
#   lists 0 to 3   the five configurations under four loads, in different orders, so that a comparison stays on one GPU
#   lists 6 and 7  the same, for a run that is too short for the others
#   list 4         the chat load from 16 to 256 requests at once: where does the committer fall behind?
#   list 5         everything copied at once, faster keys, and weights keys that expire during the run
# With fewer GPUs, it takes the lists in the order of ORDER. check.sh checks the openings that it keeps, without a GPU.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/paths.sh"; source "$HERE/gpus.sh"
RUN="${RUN:-$BASE/results/live-$(date +%m%d-%H%M)-${SLURM_JOB_ID:-0}}"; mkdir -p "$RUN"
# The longest that a server takes with its loads, and what the tables need at the end.
SERVER_S="${SERVER_S:-1400}" END_S=120
left() { echo $(( ${SLURM_JOB_END_TIME:-$(( $(date +%s) + 100000 ))} - $(date +%s) - END_S )); }
# It waits for a first GPU for as long as one server and most of another still fit, and then a little for the others.
ready_gpus "${GPU_WAIT_S:-120}" || { ready_gpus $(( $(left) - 2 * SERVER_S + 300 )) 1 && ready_gpus "${GPU_WAIT_S:-120}"; } \
  || { echo "FAILED: no GPU of this job starts"; exit 1; }
gpus=("${READY[@]}")
FOUR="generation chat mixed full"
SWEEP="chat-16 chat-32 chat-64 chat-96 chat-128 chat-192 chat-256"
lists=(
  "commit hashes bf16 noise plain" "bf16 plain noise commit hashes" "noise commit bf16 hashes plain" "hashes bf16 commit plain noise"
  "commit:sweep hashes:sweep commit:sweep hashes:sweep" "commit:copy-all commit:fast-keys commit:short-weights-keys hashes:short-weights-keys commit hashes"
  "plain commit hashes noise bf16" "commit bf16 plain noise hashes"
)
ORDER=(0 4 5 1 2 3)
[ -z "${COMPARE:-}" ] && [ "$(left)" -gt $(( 5 * SERVER_S )) ] || ORDER=(0 1 2 3 6 7)
# QUICK=1 only asks how the committer does, and what it costs beside the same server without it.
[ -z "${QUICK:-}" ] || { lists=("commit hashes" "hashes commit"); ORDER=(0 1); }
echo "$(date +%T) starts on ${#gpus[@]} GPUs with $(( $(left) / 60 )) minutes, lists ${ORDER[*]}"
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
export HOST_GB="${HOST_GB:-60}" OPENERS="${OPENERS:-16}" CHECK_LATER=1 KEEP_ONE_IN="${KEEP_ONE_IN:-10}" KV_GB="${KV_GB:-40}" GPU_GB="${GPU_GB:-180}"
count=$(( ${#gpus[@]} < ${#ORDER[@]} ? ${#gpus[@]} : ${#ORDER[@]} ))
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
