#!/usr/bin/env bash
# Standalone vLLM inference server startup script for Qwen3 series on single high-VRAM GPU (e.g. NVIDIA B200 183GB).
# Run directly on the GPU server, or invoked remotely via scripts/vllm_remote.sh.
#
# Usage:
#   bash scripts/serve_vllm.sh Qwen3-8B
#   VLLM_PORT=18000 GPU_MEM_UTIL=0.85 bash scripts/serve_vllm.sh Qwen3-32B
#   bash scripts/serve_vllm.sh /path/to/Qwen3-14B
set -euo pipefail

MODEL_ARG="${1:?Usage: $0 <Qwen3-8B|Qwen/Qwen2.5-72B-Instruct|LLM-Research/Meta-Llama-3.1-8B-Instruct|/abs/path>}"
MODELS_BASE="${MODELS_BASE:-/home/ea-ai-base-llm-1/cuisijia.1/models}"
MODEL_ROOT="${MODEL_ROOT:-${MODELS_BASE}/Qwen}"

if [[ -d "$MODEL_ARG" ]]; then
    MODEL_PATH="$MODEL_ARG"
    MODEL_BASENAME="$(basename "$MODEL_PATH")"
    MODEL_ORG="$(basename "$(dirname "$MODEL_PATH")")"
    DEFAULT_SERVED_NAME="${MODEL_ORG}/${MODEL_BASENAME}"
elif [[ "$MODEL_ARG" == */* && -d "${MODELS_BASE}/${MODEL_ARG}" ]]; then
    MODEL_PATH="${MODELS_BASE}/${MODEL_ARG}"
    MODEL_BASENAME="$(basename "$MODEL_PATH")"
    DEFAULT_SERVED_NAME="$MODEL_ARG"
else
    MODEL_BASENAME="${MODEL_ARG#Qwen/}"
    MODEL_PATH="${MODEL_ROOT}/${MODEL_BASENAME}"
    DEFAULT_SERVED_NAME="Qwen/${MODEL_BASENAME}"
fi

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "ERROR: Model directory not found: $MODEL_PATH" >&2
    exit 1
fi

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$DEFAULT_SERVED_NAME}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-18000}"
VLLM_API_KEY="${VLLM_API_KEY:-vllm}"
VLLM_DTYPE="${VLLM_DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"

# Auto-tune GPU memory utilization & concurrency by model size for 1x B200 (183GB VRAM)
# Leaves headroom for system / cluster keep-alive processes (~720 MiB).
if [[ -z "${GPU_MEM_UTIL:-}" ]]; then
    case "$MODEL_BASENAME" in
        *72B*|*70B*) GPU_MEM_UTIL="0.93" ;;
        *32B*|*27B*|*35B*) GPU_MEM_UTIL="0.88" ;;
        *)     GPU_MEM_UTIL="0.85" ;;
    esac
fi

if [[ -z "${MAX_NUM_SEQS:-}" ]]; then
    case "$MODEL_BASENAME" in
        *72B*|*70B*) MAX_NUM_SEQS="64" ;;
        *32B*|*27B*|*35B*) MAX_NUM_SEQS="128" ;;
        *)     MAX_NUM_SEQS="256" ;;
    esac
fi

EXTRA_ARGS=()
if [[ "$MODEL_BASENAME" == Qwen3* ]]; then
    EXTRA_ARGS+=(--default-chat-template-kwargs '{"enable_thinking": false}')
fi

VLLM_BIN="${VLLM_BIN:-$(command -v vllm || echo /usr/local/miniconda3/bin/vllm)}"
if [[ ! -x "$VLLM_BIN" ]]; then
    echo "ERROR: vllm executable not found: $VLLM_BIN" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

echo "[serve_vllm] Starting vLLM server:"
echo "  model_path:             $MODEL_PATH"
echo "  served_model_name:      $SERVED_MODEL_NAME"
echo "  listen:                 ${VLLM_HOST}:${VLLM_PORT}"
echo "  dtype:                  $VLLM_DTYPE"
echo "  gpu_memory_utilization: $GPU_MEM_UTIL"
echo "  max_model_len:          $MAX_MODEL_LEN"
echo "  max_num_seqs:           $MAX_NUM_SEQS"
echo "  max_num_batched_tokens: $MAX_NUM_BATCHED_TOKENS"
echo "  prefix_caching:         enabled"
echo "  extra_args:             ${EXTRA_ARGS[*]:-(none)}"

exec "$VLLM_BIN" serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host "$VLLM_HOST" \
    --port "$VLLM_PORT" \
    --dtype "$VLLM_DTYPE" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --enable-prefix-caching \
    "${EXTRA_ARGS[@]}" \
    --no-enable-log-requests \
    --api-key "$VLLM_API_KEY"
