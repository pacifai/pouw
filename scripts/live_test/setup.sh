#!/usr/bin/env bash
# Upstream's code with this branch's patches, a few MB from GitHub. It installs nothing and needs no GPU. Safe to rerun.
# The environment's proof library was built from another branch, so both need the same commit and the same patch to it.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/paths.sh"
[ -f "$MODEL/config.json" ] || { echo "no Llama 3.1 8B in $MODEL"; exit 1; }
for same in UPSTREAM 0006-return-tile-hash.patch; do cmp "$POUW/patches/$same" "$BASE/rounding/pouw/patches/$same"; done
bash "$POUW/scripts/fetch_upstream.sh" "$TREE"
python -c "
import pouw.committer, pouw.gpu_feed, vllm_miner, pearl_gemm
for module, folder in ((pouw, '$POUW/'), (vllm_miner, '$TREE/'), (pearl_gemm, '$TREE/')):
    assert module.__file__.startswith(folder), module.__file__"
echo "live test setup finished: $(git -C "$POUW" rev-parse HEAD)"
