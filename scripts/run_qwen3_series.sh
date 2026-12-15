#!/usr/bin/env bash
# Sequentially run the Qwen3 series (0.6B -> 1.7B -> 4B -> 8B -> 14B -> 32B) on basesWorkers8x8
# using vLLM on gpu-server-tmp, with 3 parallel experiment tracks per model:
#   Track 1: Prompt baselines (zero_shot, few_shot, few_shot_w_tips, few_shot_w_reflect)
#   Track 2: seer_v3 (10 batches x 20 games) -> frozen_seer_v3 (120 games incl. unseen mayari)
#   Track 3: seer_hybrid (10 batches x 20 games) -> frozen_seer_hybrid (120 games incl. unseen mayari)
#
# Usage:
#   bash scripts/run_qwen3_series.sh                        # all 6 models: 0.6B -> 32B
#   bash scripts/run_qwen3_series.sh Qwen3-0.6B Qwen3-1.7B  # specific models
#   FORCE_RERUN=1 bash scripts/run_qwen3_series.sh Qwen3-8B # re-run even if summary.md exists
set -euo pipefail

# Prevent macOS sleep during long sweeps (see docs/research_notes.md)
if [[ "$(uname -s)" == "Darwin" && -z "${MICRORTS_CAFFEINATED:-}" ]]; then
    export MICRORTS_CAFFEINATED=1
    exec caffeinate -i bash "$0" "$@"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Ensure JAVA_HOME is set for JPype on macOS even in non-interactive shells
if [[ -z "${JAVA_HOME:-}" && -d "$HOME/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home" ]]; then
    export JAVA_HOME="$HOME/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home"
    export PATH="$JAVA_HOME/bin:$PATH"
fi

PYTHON="${REPO_ROOT}/.venv/bin/python"
LOCAL_PORT="${LOCAL_PORT:-${VLLM_PORT:-18000}}"
VLLM_API_KEY="${VLLM_API_KEY:-vllm}"
FORCE_RERUN="${FORCE_RERUN:-0}"
STOP_ON_EXIT="${STOP_ON_EXIT:-1}"

export SILICONFLOW_BASE_URL="http://127.0.0.1:${LOCAL_PORT}/v1"
export FLOW_API_KEY="${VLLM_API_KEY}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

if (( $# > 0 )); then
    MODELS=("$@")
else
    MODELS=("Qwen3-0.6B" "Qwen3-1.7B" "Qwen3-4B" "Qwen3-8B" "Qwen3-14B" "Qwen3-32B")
fi

LOG_DIR="${REPO_ROOT}/tmp/qwen3_series_logs"
mkdir -p "$LOG_DIR"

cleanup() {
    if [[ "$STOP_ON_EXIT" == "1" ]]; then
        echo "[series] Cleaning up remote vLLM and SSH tunnel..."
        bash "${REPO_ROOT}/scripts/vllm_remote.sh" stop || true
    fi
}
trap cleanup EXIT

model_tag() {
    echo "${1#Qwen/}" | tr '[:upper:]' '[:lower:]' | tr '-' '_'
}

run_sweep_if_needed() {
    local exp_name="$1"
    local log_file="${LOG_DIR}/${exp_name}.log"
    local summary_file="${REPO_ROOT}/runs/${exp_name}/summary.md"

    if [[ "$FORCE_RERUN" != "1" && -f "$summary_file" ]]; then
        echo "[series] SKIP ${exp_name} (already completed: ${summary_file})"
        return 0
    fi

    echo "[series] START ${exp_name} -> ${log_file}"
    local t0
    t0="$(date +%s)"
    if "$PYTHON" -m benchmark.sweep "experiments/${exp_name}.yaml" > "$log_file" 2>&1; then
        local dt=$(( $(date +%s) - t0 ))
        echo "[series] DONE  ${exp_name} (${dt}s)"
        return 0
    else
        local rc=$?
        local dt=$(( $(date +%s) - t0 ))
        echo "[series] FAIL  ${exp_name} (rc=${rc}, ${dt}s). Tail:" >&2
        tail -n 20 "$log_file" >&2 || true
        return "$rc"
    fi
}

pool_has_plans() {
    local pool_file="$1"
    local map_name="$2"
    "$PYTHON" -c '
import sys
from llm_agents.experience import ExperiencePool
plans = ExperiencePool(sys.argv[1]).load(sys.argv[2])
sys.exit(0 if plans else 1)
' "$pool_file" "$map_name"
}

run_seer_track() {
    local tag="$1"
    local model_id="$2"
    local method="$3"
    local online_exp="${tag}_${method}_8x8"
    local frozen_exp="${tag}_frozen_${method}_8x8"
    local player_file="${model_id//\//-}"
    local pool_path="${REPO_ROOT}/runs/${online_exp}/experience/${player_file}@${method}.jsonl"

    run_sweep_if_needed "$online_exp"

    if pool_has_plans "$pool_path" "basesWorkers8x8"; then
        run_sweep_if_needed "$frozen_exp"
    else
        echo "[series] SKIP ${frozen_exp}: online pool has 0 won plans (${pool_path})"
    fi
}

for raw_model in "${MODELS[@]}"; do
    model="${raw_model#Qwen/}"
    model_id="Qwen/${model}"
    tag="$(model_tag "$model")"

    echo ""
    echo "========================================================================"
    echo "[series] $(date '+%F %T') Model: ${model_id} (tag=${tag})"
    echo "========================================================================"

    # Skip starting vLLM if all 5 experiments for this model are already done
    if [[ "$FORCE_RERUN" != "1" ]] \
        && [[ -f "runs/${tag}_baselines_8x8/summary.md" ]] \
        && [[ -f "runs/${tag}_seer_v3_8x8/summary.md" ]] \
        && [[ -f "runs/${tag}_seer_hybrid_8x8/summary.md" ]] \
        && [[ -f "runs/${tag}_frozen_seer_v3_8x8/summary.md" ]] \
        && [[ -f "runs/${tag}_frozen_seer_hybrid_8x8/summary.md" ]]; then
        echo "[series] All experiments already completed for ${model_id}, skipping!"
        continue
    fi

    bash "${REPO_ROOT}/scripts/vllm_remote.sh" start "$model"

    echo "[series] Smoke-testing ${model_id} via llm_agents.llm..."
    smoke_out="$("$PYTHON" -m llm_agents.llm "$model_id")"
    echo "[series] Smoke reply: ${smoke_out:0:120}"
    if [[ "$smoke_out" == *"<think>"* ]]; then
        echo "[series] ERROR: Unexpected <think> block in non-thinking mode!" >&2
        exit 1
    fi

    t_model_start="$(date +%s)"

    # Launch 3 parallel tracks against the same high-throughput B200 vLLM instance
    run_sweep_if_needed "${tag}_baselines_8x8" &
    pid_base=$!

    run_seer_track "$tag" "$model_id" "seer_v3" &
    pid_v3=$!

    run_seer_track "$tag" "$model_id" "seer_hybrid" &
    pid_hyb=$!

    rc_base=0; rc_v3=0; rc_hyb=0
    wait "$pid_base" || rc_base=$?
    wait "$pid_v3"   || rc_v3=$?
    wait "$pid_hyb"  || rc_hyb=$?

    t_model_dt=$(( $(date +%s) - t_model_start ))
    echo "[series] Completed ${model_id} in ${t_model_dt}s (rc: base=${rc_base}, v3=${rc_v3}, hybrid=${rc_hyb})"

    # Generate separate online (5-bot) and frozen (6-bot incl. mayari) combined reports
    online_dirs=()
    for d in \
        "runs/${tag}_baselines_8x8" \
        "runs/${tag}_seer_v3_8x8" \
        "runs/${tag}_seer_hybrid_8x8"; do
        [[ -d "$d" ]] && online_dirs+=("$d")
    done
    if (( ${#online_dirs[@]} > 0 )); then
        "$PYTHON" -m benchmark.evaluate "${online_dirs[@]}" --out "runs/${tag}_8x8_online_summary.md" >/dev/null || true
        echo "[series] Online report written -> runs/${tag}_8x8_online_summary.md"
    fi

    frozen_dirs=()
    for d in \
        "runs/${tag}_frozen_seer_v3_8x8" \
        "runs/${tag}_frozen_seer_hybrid_8x8"; do
        [[ -d "$d" ]] && frozen_dirs+=("$d")
    done
    if (( ${#frozen_dirs[@]} > 0 )); then
        "$PYTHON" -m benchmark.evaluate "${frozen_dirs[@]}" --out "runs/${tag}_8x8_frozen_summary.md" >/dev/null || true
        echo "[series] Frozen report written -> runs/${tag}_8x8_frozen_summary.md"
    fi

    if (( rc_base != 0 || rc_v3 != 0 || rc_hyb != 0 )); then
        echo "[series] WARNING: One or more tracks failed for ${model_id}; continuing to next model." >&2
    fi
done

echo ""
echo "========================================================================"
echo "[series] $(date '+%F %T') All requested Qwen3 series experiments finished!"
echo "========================================================================"
