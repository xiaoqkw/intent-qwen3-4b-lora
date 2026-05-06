#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-outputs/qwen3_4b_lora_server_merged}"
SERVED_MODEL_NAME="${2:-intent-qwen3-4b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-auto}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

echo "Starting vLLM server..."
echo "MODEL_PATH=${MODEL_PATH}"
echo "SERVED_MODEL_NAME=${SERVED_MODEL_NAME}"
echo "HOST=${HOST}"
echo "PORT=${PORT}"

python scripts/run_vllm_server.py "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
