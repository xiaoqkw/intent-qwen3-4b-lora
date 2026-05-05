#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "CONDA_PREFIX is not set. Activate the lora-qwen35 environment first." >&2
  exit 1
fi

export USE_MODELSCOPE_HUB="${USE_MODELSCOPE_HUB:-1}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/root/autodl-tmp/.cache/modelscope}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/.cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="/root/autodl-tmp/LLaMA-Factory/src${PYTHONPATH:+:${PYTHONPATH}}"

cd "${PROJECT_ROOT}"
exec llamafactory-cli export configs/export_merge_qwen3_4b.yaml
