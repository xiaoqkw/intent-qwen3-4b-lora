#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LLAMA_FACTORY_ROOT="${LLAMA_FACTORY_ROOT:-/root/autodl-tmp/LLaMA-Factory}"
CUDA_LIB_ROOT="${CUDA_LIB_ROOT:-/usr/local/cuda/lib64}"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "CONDA_PREFIX is not set. Activate the lora-qwen35 environment first." >&2
  exit 1
fi

export USE_MODELSCOPE_HUB="${USE_MODELSCOPE_HUB:-1}"
export ALLOW_EXTRA_ARGS="${ALLOW_EXTRA_ARGS:-true}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/root/autodl-tmp/.cache/modelscope}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/.cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${CUDA_LIB_ROOT}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

mkdir -p "${MODELSCOPE_CACHE}" "${HF_HOME}"

if [[ -d "${LLAMA_FACTORY_ROOT}/src" ]]; then
  export PYTHONPATH="${LLAMA_FACTORY_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi

cd "${PROJECT_ROOT}"
exec llamafactory-cli webui
