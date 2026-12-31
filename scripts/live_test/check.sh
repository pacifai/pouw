#!/bin/bash
# Checks the openings of the runs in the given folders on CPUs, and shows the results. BASE is as in paths.sh.
#   sbatch --cpus-per-task=32 --mem=200G --time=2:00:00 --wrap "bash scripts/live_test/check.sh <run's folder>..."
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/paths.sh"
for run in "$@"; do
  python "$HERE/check.py" "$run" "${PROCESSES:-8}" "$MODEL"
  find "$run" -name commitments.jsonl | sort | while read -r log; do
    echo "== $(dirname "$log")"; python "$HERE/look.py" "$(dirname "$log")"
  done
  python "$HERE/tally.py" "$run"
done
