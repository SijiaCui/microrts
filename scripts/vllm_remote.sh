#!/usr/bin/env bash
# Manage remote vLLM server on gpu-server-tmp and local SSH port-forwarding tunnel.
#
# Usage:
#   bash scripts/vllm_remote.sh start Qwen3-8B
#   bash scripts/vllm_remote.sh status
#   bash scripts/vllm_remote.sh logs [80]
#   bash scripts/vllm_remote.sh tunnel
#   bash scripts/vllm_remote.sh stop
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_HOST="${REMOTE_HOST:-gpu-server-tmp}"
REMOTE_PORT="${VLLM_PORT:-18000}"
LOCAL_PORT="${LOCAL_PORT:-$REMOTE_PORT}"
VLLM_API_KEY="${VLLM_API_KEY:-vllm}"
REMOTE_SCRIPT="/tmp/microrts_serve_vllm.sh"
REMOTE_PID_FILE="/tmp/microrts_vllm_${REMOTE_PORT}.pid"
REMOTE_LOG_FILE="/tmp/microrts_vllm_${REMOTE_PORT}.log"
TUNNEL_CTL="/tmp/microrts_vllm_tunnel_${LOCAL_PORT}.ctl"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-600}"
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"
export no_proxy="${no_proxy:-localhost,127.0.0.1}"

ensure_tunnel() {
    if ssh -S "$TUNNEL_CTL" -O check "$REMOTE_HOST" >/dev/null 2>&1; then
        return 0
    fi
    rm -f "$TUNNEL_CTL"
    echo "[vllm_remote] Opening SSH tunnel 127.0.0.1:${LOCAL_PORT} -> ${REMOTE_HOST}:127.0.0.1:${REMOTE_PORT}"
    ssh -fN -M -S "$TUNNEL_CTL" \
        -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 \
        -o ServerAliveCountMax=3 \
        -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
        "$REMOTE_HOST"
}

close_tunnel() {
    if ssh -S "$TUNNEL_CTL" -O check "$REMOTE_HOST" >/dev/null 2>&1; then
        echo "[vllm_remote] Closing SSH tunnel on local port ${LOCAL_PORT}"
        ssh -S "$TUNNEL_CTL" -O exit "$REMOTE_HOST" >/dev/null 2>&1 || true
    fi
    rm -f "$TUNNEL_CTL"
}

stop_remote() {
    echo "[vllm_remote] Stopping managed vLLM on ${REMOTE_HOST} (port ${REMOTE_PORT})..."
    ssh -o ConnectTimeout=10 "$REMOTE_HOST" "
        set -e
        if [ -f '$REMOTE_PID_FILE' ]; then
            PID=\$(cat '$REMOTE_PID_FILE' 2>/dev/null || true)
            if [ -n \"\$PID\" ] && kill -0 \"\$PID\" 2>/dev/null; then
                echo \"  Sending SIGTERM to process group -\$PID\"
                kill -TERM -\"\$PID\" 2>/dev/null || kill -TERM \"\$PID\" 2>/dev/null || true
                for _ in \$(seq 1 30); do
                    if ! kill -0 \"\$PID\" 2>/dev/null; then
                        break
                    fi
                    sleep 1
                done
                if kill -0 \"\$PID\" 2>/dev/null; then
                    echo \"  Force killing process group -\$PID\"
                    kill -KILL -\"\$PID\" 2>/dev/null || kill -KILL \"\$PID\" 2>/dev/null || true
                    sleep 2
                fi
            fi
            rm -f '$REMOTE_PID_FILE'
        fi
        # Wait briefly for GPU memory cleanup
        sleep 2
    "
}

start_remote() {
    local model="${1:?Usage: $0 start <Qwen3-8B|Qwen/Qwen2.5-72B-Instruct|LLM-Research/Meta-Llama-3.1-8B-Instruct>}"
    local expected_id
    if [[ "$model" == /* ]]; then
        expected_id="$(basename "$(dirname "$model")")/$(basename "$model")"
    elif [[ "$model" == */* ]]; then
        expected_id="$model"
    else
        expected_id="Qwen/${model}"
    fi

    # Reuse already-running managed vLLM if it is serving the requested model
    if ssh -o ConnectTimeout=10 "$REMOTE_HOST" "[ -f '$REMOTE_PID_FILE' ] && kill -0 \$(cat '$REMOTE_PID_FILE') 2>/dev/null"; then
        ensure_tunnel
        local models_json
        models_json="$(curl -fsS -H "Authorization: Bearer ${VLLM_API_KEY}" "http://127.0.0.1:${LOCAL_PORT}/v1/models" 2>/dev/null || true)"
        if [[ "$models_json" == *"\"id\":\"${expected_id}\""* || "$models_json" == *"\"id\": \"${expected_id}\""* ]]; then
            echo "[vllm_remote] Reusing already-running ${expected_id} on ${REMOTE_HOST}:${REMOTE_PORT}"
            echo "$models_json"
            return 0
        fi
    fi

    stop_remote

    echo "[vllm_remote] Syncing scripts/serve_vllm.sh -> ${REMOTE_HOST}:${REMOTE_SCRIPT}"
    ssh -o ConnectTimeout=10 "$REMOTE_HOST" "cat > '$REMOTE_SCRIPT' && chmod +x '$REMOTE_SCRIPT'" < "${SCRIPT_DIR}/serve_vllm.sh"

    echo "[vllm_remote] Launching vLLM for ${model} on ${REMOTE_HOST}:${REMOTE_PORT}..."
    ssh -o ConnectTimeout=10 "$REMOTE_HOST" "
        rm -f '$REMOTE_LOG_FILE'
        VLLM_HOST=127.0.0.1 \
        VLLM_PORT='${REMOTE_PORT}' \
        VLLM_API_KEY='${VLLM_API_KEY}' \
        GPU_MEM_UTIL='${GPU_MEM_UTIL:-}' \
        MAX_MODEL_LEN='${MAX_MODEL_LEN:-}' \
        MAX_NUM_SEQS='${MAX_NUM_SEQS:-}' \
        MAX_NUM_BATCHED_TOKENS='${MAX_NUM_BATCHED_TOKENS:-}' \
        setsid bash '$REMOTE_SCRIPT' '${model}' > '$REMOTE_LOG_FILE' 2>&1 < /dev/null &
        echo \$! > '$REMOTE_PID_FILE'
        echo \"  Started PID \$(cat '$REMOTE_PID_FILE')\"
    "

    ensure_tunnel

    echo "[vllm_remote] Waiting for http://127.0.0.1:${LOCAL_PORT}/v1/models (timeout ${STARTUP_TIMEOUT}s)..."
    local elapsed=0
    while (( elapsed < STARTUP_TIMEOUT )); do
        if curl -fsS -H "Authorization: Bearer ${VLLM_API_KEY}" "http://127.0.0.1:${LOCAL_PORT}/v1/models" >/dev/null 2>&1; then
            echo "[vllm_remote] Ready in ${elapsed}s!"
            curl -fsS -H "Authorization: Bearer ${VLLM_API_KEY}" "http://127.0.0.1:${LOCAL_PORT}/v1/models"
            echo ""
            return 0
        fi
        if (( elapsed > 0 && elapsed % 10 == 0 )); then
            if ! ssh -o ConnectTimeout=10 "$REMOTE_HOST" "[ -f '$REMOTE_PID_FILE' ] && kill -0 \$(cat '$REMOTE_PID_FILE') 2>/dev/null"; then
                echo "[vllm_remote] ERROR: Remote vLLM process exited unexpectedly! Last 60 log lines:" >&2
                ssh -o ConnectTimeout=10 "$REMOTE_HOST" "tail -n 60 '$REMOTE_LOG_FILE' 2>/dev/null || true" >&2
                return 1
            fi
            echo "  still loading (${elapsed}s)..."
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    echo "[vllm_remote] ERROR: Timed out after ${STARTUP_TIMEOUT}s waiting for vLLM. Last 60 log lines:" >&2
    ssh -o ConnectTimeout=10 "$REMOTE_HOST" "tail -n 60 '$REMOTE_LOG_FILE' 2>/dev/null || true" >&2
    return 1
}

status_remote() {
    echo "=== Remote vLLM Process & GPU ==="
    ssh -o ConnectTimeout=10 "$REMOTE_HOST" "
        if [ -f '$REMOTE_PID_FILE' ]; then
            PID=\$(cat '$REMOTE_PID_FILE')
            if kill -0 \"\$PID\" 2>/dev/null; then
                echo \"Managed vLLM: RUNNING (PID \$PID)\"
            else
                echo \"Managed vLLM: DEAD (stale PID \$PID)\"
            fi
        else
            echo \"Managed vLLM: STOPPED\"
        fi
        nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
    "
    echo "=== Local SSH Tunnel ==="
    if ssh -S "$TUNNEL_CTL" -O check "$REMOTE_HOST" >/dev/null 2>&1; then
        echo "Tunnel 127.0.0.1:${LOCAL_PORT} -> ${REMOTE_HOST}:${REMOTE_PORT}: ACTIVE"
        curl -fsS -H "Authorization: Bearer ${VLLM_API_KEY}" "http://127.0.0.1:${LOCAL_PORT}/v1/models" 2>/dev/null && echo "" || echo "API not responding"
    else
        echo "Tunnel: INACTIVE"
    fi
}

logs_remote() {
    local lines="${1:-80}"
    ssh -o ConnectTimeout=10 "$REMOTE_HOST" "tail -n '${lines}' '$REMOTE_LOG_FILE' 2>/dev/null || echo '(no log file)'"
}

cmd="${1:-}"
shift || true
case "$cmd" in
    start)  start_remote "$@" ;;
    stop)   stop_remote; close_tunnel ;;
    tunnel) ensure_tunnel ;;
    status) status_remote ;;
    logs)   logs_remote "$@" ;;
    *)
        echo "Usage: $0 {start <model>|stop|status|logs [N]|tunnel}" >&2
        exit 1
        ;;
esac
