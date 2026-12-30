#!/usr/bin/env bash
# A first run on one GPU of any kind, about 25 minutes: does the committer work beside a server, before the long run.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/paths.sh"; source "$HERE/gpus.sh"
RUN="$BASE/results/live-rehearsal-$(date +%m%d-%H%M)-${SLURM_JOB_ID:-0}"; mkdir -p "$RUN"
# With more than one GPU in the job, it takes the first that starts.
ready_gpus "${GPU_WAIT_S:-1200}" 1 || { echo "REHEARSAL FAILED: no GPU of this job starts"; exit 1; }
export CUDA_VISIBLE_DEVICES="${READY[0]}"
memory=$(( $(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=memory.total --format=csv,noheader,nounits) / 1000 ))
# 45 GB for the weights, their noise, what each layer keeps, and the graphs.
export KV_GB="${KV_GB:-$(( memory > 120 ? 40 : 12 ))}"; export GPU_GB="${GPU_GB:-$(( memory - KV_GB - (memory > 120 ? 55 : 38) ))}"
echo "GPU $memory GB, $KV_GB for requests, $GPU_GB for the committer"
echo "== the feed and the committer alone, on this GPU"
if python -c "import pytest" 2>/dev/null; then
  (cd "$POUW" && python -m pytest -q -p no:cacheprovider tests/test_committer.py -k passes_become) || { echo "REHEARSAL FAILED before any server"; exit 1; }
else echo "skipped, since this environment has no pytest"; fi
# Weights keys that expire after four minutes, so that new noise is made for the weights while the server runs.
export W_INTERVAL_S="${W_INTERVAL_S:-60}"
KEEP_TRANSCRIPT= bash "$HERE/server.sh" commit "$RUN/commit" $((20000 + RANDOM % 10000)) ${LOADS:-smoke generation chat} 2>&1
code=$?; echo "exit $code"; ls -la "$RUN/commit"
echo "== the committer's log"; grep -v '"load"' "$RUN/commit/commitments.jsonl" | cut -c1-600 | head -40; grep '"load"' "$RUN/commit/commitments.jsonl" | tail -40
echo "== the end of the server's log"; grep -v "HTTP/1.1" "$RUN/commit/vllm.log" | tail -60 | cut -c1-400
echo "results: $RUN"
[ "$code" = 0 ] && echo "REHEARSAL PASSED" || echo "REHEARSAL FAILED"
exit "$code"
