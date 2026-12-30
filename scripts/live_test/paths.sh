# Where everything is. BASE is a folder with the environment, upstream's code with this branch's patches, and the model.
BASE="${BASE:?set BASE}"
POUW="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TREE="${TREE:-$BASE/upstream-live}"
VENV="${VENV:-$BASE/rounding/upstream/.venv}"
MODEL="${MODEL:-$BASE/llama-3.1-8b}"
export PYTHONPATH="$POUW/src:$TREE/miner/pearl-gemm/src:$TREE/miner/vllm-miner/src"
export HF_HOME="$BASE/hf" HF_HUB_OFFLINE=1 PATH="$VENV/bin:$HOME/.local/bin:$PATH"
# Without a compiler, vLLM needs PyTorch's sampler and, on a B300, FlashAttention.
[ -n "${CUDA_HOME:-}" ] || export VLLM_USE_FLASHINFER_SAMPLER=0 ATTENTION=FLASH_ATTN
