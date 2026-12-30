# ready_gpus <seconds> [<enough>]: sets READY to the job's GPUs that CUDA can use. It waits that long for the others, or
# until enough of them start.
# A GPU in confidential computing mode refuses work with error 802, "system not yet initialized", until its host marks it ready.
starts() { CUDA_VISIBLE_DEVICES="$1" timeout 120 python -c "import torch; torch.zeros(1, device='cuda').add_(1)" 2>&1; }
ready_gpus() {
  local until=$(( $(date +%s) + $1 )) gpu enough=${2:-1000} error waiting later
  READY=(); IFS=, read -ra waiting <<< "${CUDA_VISIBLE_DEVICES:-0}"
  while :; do
    later=()
    for gpu in "${waiting[@]}"; do
      if error=$(starts "$gpu"); then READY+=("$gpu"); else later+=("$gpu"); echo "$(date +%T) GPU $gpu doesn't start: $(tail -c 300 <<< "$error" | tr "\n" " ")"; fi
    done
    waiting=(${later[@]+"${later[@]}"})
    [ "${#waiting[@]}" -gt 0 ] && [ "${#READY[@]}" -lt "$enough" ] && [ "$(date +%s)" -lt "$until" ] || break
    sleep "${POLL_S:-30}"
  done
  echo "GPUs that start: ${READY[*]:-none}. GPUs that don't: ${waiting[*]:-none}"
  [ "${#waiting[@]}" = 0 ] || { nvidia-smi conf-compute -grs; nvidia-smi conf-compute -f; nvidia-smi --query-gpu=index,pci.bus_id --format=csv
    nvidia-smi -q | grep -A4 -i "fabric"; } 2>&1 | head -60
  [ "${#READY[@]}" -gt 0 ]
}
