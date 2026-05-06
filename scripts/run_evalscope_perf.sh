#!/usr/bin/env bash
set -euo pipefail

URL="${URL:-http://127.0.0.1:8000/v1/chat/completions}"
MODEL_NAME="${MODEL_NAME:-intent-qwen3-4b}"
PARALLEL="${PARALLEL:-1 4 8 16 32}"
NUMBER="${NUMBER:-10 40 80 160 320}"
READ_TIMEOUT="${READ_TIMEOUT:-120}"
CONNECT_TIMEOUT="${CONNECT_TIMEOUT:-30}"
OUTPUTS_DIR="${OUTPUTS_DIR:-eval/evalscope_perf}"
LOG_EVERY_N_QUERY="${LOG_EVERY_N_QUERY:-20}"
DATASET_PATH="${DATASET_PATH:-benchmarks/evalscope/utterances.txt}"
QUERY_TEMPLATE_PATH="${QUERY_TEMPLATE_PATH:-benchmarks/evalscope/query_template.json}"

if ! command -v evalscope >/dev/null 2>&1; then
  echo "evalscope command not found. Install it first:" >&2
  echo "  pip install 'evalscope[perf]' -U" >&2
  exit 1
fi

echo "Running EvalScope perf test..."
echo "URL=${URL}"
echo "MODEL_NAME=${MODEL_NAME}"
echo "PARALLEL=${PARALLEL}"
echo "NUMBER=${NUMBER}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "QUERY_TEMPLATE_PATH=${QUERY_TEMPLATE_PATH}"

evalscope perf \
  --url "${URL}" \
  --api openai \
  --model "${MODEL_NAME}" \
  --parallel ${PARALLEL} \
  --number ${NUMBER} \
  --dataset line_by_line \
  --dataset-path "${DATASET_PATH}" \
  --query-template "@${QUERY_TEMPLATE_PATH}" \
  --read-timeout "${READ_TIMEOUT}" \
  --connect-timeout "${CONNECT_TIMEOUT}" \
  --max-prompt-length 2048 \
  --max-tokens 64 \
  --temperature 0 \
  --log-every-n-query "${LOG_EVERY_N_QUERY}" \
  --outputs-dir "${OUTPUTS_DIR}"
