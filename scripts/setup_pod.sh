#!/usr/bin/env bash
# Install the upstream vLLM plugin on a fresh H100 pod, and download the model.
#
# Runs on the pod, not your laptop. It installs uv and Rust, checks out
# upstream at the commit in patches/UPSTREAM with this repo's patches applied,
# and builds the vLLM plugin with everything it depends on: the kernels, the
# proof library, and vLLM. It then installs pouw's dependencies from
# pyproject.toml into upstream's environment. You can rerun it safely.
#
# CONFIG names the config file, by default the repository's pouw.toml. Its
# [model] table names the Hugging Face checkpoint to download, a bf16 one.
#
# UPSTREAM_DIR and MODEL name where upstream and the checkpoint go, for a host
# where you aren't root.
#
# Expects a host whose driver supports CUDA 13, because upstream builds against
# PyTorch for CUDA 13.0, and a root user or an installed libatomic.
set -euo pipefail

UPSTREAM_DIR="${UPSTREAM_DIR:-/opt/upstream}"
MODEL="${MODEL:-/root/model}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$REPO/pouw.toml}"

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if ! command -v cargo >/dev/null && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
# The plugin's kernels link libatomic, which the CUDA image lacks.
ldconfig -p | grep -q libatomic.so.1 || { apt-get update -q >/dev/null && apt-get install -y -q libatomic1 >/dev/null; }

bash "$REPO/scripts/fetch_upstream.sh" "$UPSTREAM_DIR"

cd "$UPSTREAM_DIR"
uv python install 3.12
# uv doesn't notice changed Rust sources, so rebuild the proof library every
# time to pick up the patches.
uv sync --package vllm-miner --reinstall-package py-pearl-mining
uv pip install -q --python "$UPSTREAM_DIR/.venv/bin/python" -r "$REPO/pyproject.toml"

model=$(PYTHONPATH="$REPO/src" "$UPSTREAM_DIR/.venv/bin/python" -m pouw settings model.repo model.revision \
  --settings "$CONFIG")
read -r MODEL_REPO MODEL_REVISION <<< "$model"
# Download again when the config file names another revision than the one here.
if [ "$(cat "$MODEL/.revision" 2>/dev/null)" != "$MODEL_REVISION" ]; then
  uvx --from huggingface_hub hf download "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir "$MODEL"
  echo "$MODEL_REVISION" > "$MODEL/.revision"
fi

uv run python -c "import torch, vllm, pearl_gemm, pearl_mining; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.get_device_name(0)); print('vllm', vllm.__version__)"
