#!/usr/bin/env bash
# Overnight B200 experiment orchestrator (2026-12-16).
#
# Usage:
#   bash scripts/run_overnight_20261216.sh batch1   # bot_baselines_twobases + Qwen3 0.6B, 1.7B, 4B, 8B
#   bash scripts/run_overnight_20261216.sh batch2   # Qwen3 14B, 32B
#   bash scripts/run_overnight_20261216.sh batch3   # Llama-3.1-8B, Qwen2.5-7B, Qwen2.5-32B, Qwen2.5-72B
#   bash scripts/run_overnight_20261216.sh <phase>...
set -euo pipefail

# Prevent macOS sleep during overnight sweeps
if [[ "$(uname -s)" == "Darwin" && -z "${MICRORTS_CAFFEINATED:-}" ]]; then
    export MICRORTS_CAFFEINATED=1
    exec caffeinate -i bash "$0" "$@"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -z "${JAVA_HOME:-}" && -d "$HOME/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home" ]]; then
    export JAVA_HOME="$HOME/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home"
    export PATH="$JAVA_HOME/bin:$PATH"
fi

PYTHON="${REPO_ROOT}/.venv/bin/python"
LOCAL_PORT="${LOCAL_PORT:-${VLLM_PORT:-18000}}"
VLLM_API_KEY="${VLLM_API_KEY:-vllm}"
FORCE_RERUN="${FORCE_RERUN:-0}"
STOP_ON_EXIT="${STOP_ON_EXIT:-0}"

export SILICONFLOW_BASE_URL="http://127.0.0.1:${LOCAL_PORT}/v1"
export FLOW_API_KEY="${VLLM_API_KEY}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

LOG_DIR="${REPO_ROOT}/tmp/overnight_20261216_logs"
mkdir -p "$LOG_DIR"

WATCHDOG_PID=""
TUNNEL_CTL="/tmp/microrts_vllm_tunnel_${LOCAL_PORT}.ctl"

start_tunnel_watchdog() {
    stop_tunnel_watchdog
    (
        while true; do
            sleep 2
            if ! ssh -S "$TUNNEL_CTL" -O check "${REMOTE_HOST:-gpu-server-tmp}" >/dev/null 2>&1; then
                echo "[watchdog] $(date '+%H:%M:%S') SSH tunnel dropped! Reconnecting..." >&2
                bash "${REPO_ROOT}/scripts/vllm_remote.sh" tunnel >/dev/null 2>&1 || true
            fi
        done
    ) &
    WATCHDOG_PID=$!
}

stop_tunnel_watchdog() {
    if [[ -n "${WATCHDOG_PID:-}" ]]; then
        kill "$WATCHDOG_PID" 2>/dev/null || true
        wait "$WATCHDOG_PID" 2>/dev/null || true
        WATCHDOG_PID=""
    fi
}

cleanup() {
    stop_tunnel_watchdog
    if [[ "$STOP_ON_EXIT" == "1" ]]; then
        echo "[overnight] Cleaning up remote vLLM and SSH tunnel..."
        bash "${REPO_ROOT}/scripts/vllm_remote.sh" stop || true
    fi
}
trap cleanup EXIT

run_sweep_if_needed() {
    local exp_name="$1"
    local log_file="${LOG_DIR}/${exp_name}.log"
    local summary_file="${REPO_ROOT}/runs/${exp_name}/summary.md"

    if [[ "$FORCE_RERUN" != "1" && -f "$summary_file" ]]; then
        echo "[overnight] SKIP ${exp_name} (completed)"
        return 0
    fi

    # Ensure SSH tunnel is healthy before starting sweep
    if [[ "$exp_name" != bot_baselines* ]]; then
        bash "${REPO_ROOT}/scripts/vllm_remote.sh" tunnel >/dev/null 2>&1 || true
    fi

    echo "[overnight] $(date '+%H:%M:%S') START ${exp_name}"
    local t0
    t0="$(date +%s)"
    if "$PYTHON" -m benchmark.sweep "experiments/${exp_name}.yaml" > "$log_file" 2>&1; then
        local dt=$(( $(date +%s) - t0 ))
        echo "[overnight] $(date '+%H:%M:%S') DONE  ${exp_name} (${dt}s)"
        return 0
    else
        local rc=$?
        local dt=$(( $(date +%s) - t0 ))
        echo "[overnight] $(date '+%H:%M:%S') FAIL  ${exp_name} (rc=${rc}, ${dt}s). Tail:" >&2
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

run_online_then_frozen() {
    local online_exp="$1"
    local frozen_exp="$2"
    local pool_file="$3"
    local map_name="$4"
    run_sweep_if_needed "$online_exp"
    if pool_has_plans "$pool_file" "$map_name"; then
        run_sweep_if_needed "$frozen_exp"
    else
        echo "[overnight] SKIP ${frozen_exp}: pool has 0 won plans (${pool_file})"
    fi
}

start_and_smoke() {
    local model_arg="$1"
    local model_id="$2"
    local check_no_think="${3:-1}"
    echo ""
    echo "========================================================================"
    echo "[overnight] $(date '+%F %T') Loading model: ${model_id} (arg=${model_arg})"
    echo "========================================================================"
    stop_tunnel_watchdog
    bash "${REPO_ROOT}/scripts/vllm_remote.sh" start "$model_arg"
    start_tunnel_watchdog
    local smoke_out
    smoke_out="$("$PYTHON" -m llm_agents.llm "$model_id")"
    echo "[overnight] Smoke reply (${model_id}): ${smoke_out:0:120}"
    if [[ "$check_no_think" == "1" && "$smoke_out" == *"<think>"* ]]; then
        echo "[overnight] ERROR: Unexpected <think> block in non-thinking mode for ${model_id}!" >&2
        exit 1
    fi
}

wait_pids() {
    local any_fail=0
    for p in "$@"; do
        wait "$p" || any_fail=1
    done
    if (( any_fail != 0 )); then
        echo "[overnight] WARNING: One or more parallel tracks failed in this wave." >&2
    fi
}

# Helper for running 4 tracks (s2/s3 of seer_v3 & seer_hybrid + transfer8b) for any Qwen3 size
run_qwen3_8x8_seeds_and_transfer() {
    local tag="$1"
    local model_id="$2"
    local pfx="${model_id//\//-}"

    # Wave A: s2 & s3 online + frozen in 4 parallel tracks (4 x jobs:4 = 16 JVMs)
    local p1 p2 p3 p4
    run_online_then_frozen "${tag}_seer_v3_8x8_s2" "${tag}_frozen_seer_v3_8x8_s2" \
        "runs/${tag}_seer_v3_8x8_s2/experience/${pfx}@seer_v3.jsonl" "basesWorkers8x8" & p1=$!
    run_online_then_frozen "${tag}_seer_v3_8x8_s3" "${tag}_frozen_seer_v3_8x8_s3" \
        "runs/${tag}_seer_v3_8x8_s3/experience/${pfx}@seer_v3.jsonl" "basesWorkers8x8" & p2=$!
    run_online_then_frozen "${tag}_seer_hybrid_8x8_s2" "${tag}_frozen_seer_hybrid_8x8_s2" \
        "runs/${tag}_seer_hybrid_8x8_s2/experience/${pfx}@seer_hybrid.jsonl" "basesWorkers8x8" & p3=$!
    run_online_then_frozen "${tag}_seer_hybrid_8x8_s3" "${tag}_frozen_seer_hybrid_8x8_s3" \
        "runs/${tag}_seer_hybrid_8x8_s3/experience/${pfx}@seer_hybrid.jsonl" "basesWorkers8x8" & p4=$!
    wait_pids "$p1" "$p2" "$p3" "$p4"

    # Wave B: Cross-model experience transfer from champion 8B pool (2 parallel tracks)
    run_sweep_if_needed "${tag}_transfer8b_v3_8x8" & p1=$!
    run_sweep_if_needed "${tag}_transfer8b_hybrid_8x8" & p2=$!
    wait_pids "$p1" "$p2"
}

run_qwen3_melee6() {
    local tag="$1"
    local model_id="$2"
    local pfx="${model_id//\//-}"
    local p1 p2 p3
    run_sweep_if_needed "${tag}_baselines_melee6" & p1=$!
    run_online_then_frozen "${tag}_seer_v3_melee6" "${tag}_frozen_seer_v3_melee6" \
        "runs/${tag}_seer_v3_melee6/experience/${pfx}@seer_v3.jsonl" "melee8x8Mixed6" & p2=$!
    run_online_then_frozen "${tag}_seer_hybrid_v2_melee6" "${tag}_frozen_seer_hybrid_v2_melee6" \
        "runs/${tag}_seer_hybrid_v2_melee6/experience/${pfx}@seer_hybrid_v2.jsonl" "melee8x8Mixed6" & p3=$!
    wait_pids "$p1" "$p2" "$p3"
}

run_qwen3_16x16() {
    local tag="$1"
    local model_id="$2"
    local pfx="${model_id//\//-}"
    local p1 p2 p3
    run_sweep_if_needed "${tag}_baselines_16x16" & p1=$!
    run_online_then_frozen "${tag}_seer_v3_16x16" "${tag}_frozen_seer_hybrid_v2_from_v3_16x16" \
        "runs/${tag}_seer_v3_16x16/experience/${pfx}@seer_v3.jsonl" "basesWorkers16x16" & p2=$!
    run_sweep_if_needed "${tag}_seer_hybrid_v2_16x16" & p3=$!
    wait_pids "$p1" "$p2" "$p3"
}

run_qwen3_twobases() {
    local tag="$1"
    local model_id="$2"
    local pfx="${model_id//\//-}"
    local p1 p2 p3
    run_sweep_if_needed "${tag}_baselines_twobases" & p1=$!
    run_online_then_frozen "${tag}_seer_v3_twobases" "${tag}_frozen_seer_v3_twobases" \
        "runs/${tag}_seer_v3_twobases/experience/${pfx}@seer_v3.jsonl" "TwoBasesWorkers8x8" & p2=$!
    run_online_then_frozen "${tag}_seer_hybrid_v2_twobases" "${tag}_frozen_seer_hybrid_v2_twobases" \
        "runs/${tag}_seer_hybrid_v2_twobases/experience/${pfx}@seer_hybrid_v2.jsonl" "TwoBasesWorkers8x8" & p3=$!
    wait_pids "$p1" "$p2" "$p3"
}

phase_bots() {
    run_sweep_if_needed "bot_baselines_twobases"
}

phase_0.6b() {
    start_and_smoke "Qwen3-0.6B" "Qwen/Qwen3-0.6B" 1
    run_qwen3_8x8_seeds_and_transfer "qwen3_0.6b" "Qwen/Qwen3-0.6B"
}

phase_1.7b() {
    start_and_smoke "Qwen3-1.7B" "Qwen/Qwen3-1.7B" 1
    run_qwen3_8x8_seeds_and_transfer "qwen3_1.7b" "Qwen/Qwen3-1.7B"
    run_qwen3_melee6 "qwen3_1.7b" "Qwen/Qwen3-1.7B"
}

phase_4b() {
    start_and_smoke "Qwen3-4B" "Qwen/Qwen3-4B" 1
    run_qwen3_8x8_seeds_and_transfer "qwen3_4b" "Qwen/Qwen3-4B"
    run_qwen3_melee6 "qwen3_4b" "Qwen/Qwen3-4B"
    run_qwen3_16x16 "qwen3_4b" "Qwen/Qwen3-4B"
}

phase_8b() {
    local tag="qwen3_8b"
    local model_id="Qwen/Qwen3-8B"
    local pfx="Qwen-Qwen3-8B"
    start_and_smoke "Qwen3-8B" "$model_id" 1

    # 1) 8x8 s2/s3 + transfer8b
    run_qwen3_8x8_seeds_and_transfer "$tag" "$model_id"

    # 2) 3-seed seer_hybrid_v2 validation on 8x8
    local p1 p2 p3
    run_online_then_frozen "${tag}_seer_hybrid_v2_8x8" "${tag}_frozen_seer_hybrid_v2_8x8" \
        "runs/${tag}_seer_hybrid_v2_8x8/experience/${pfx}@seer_hybrid_v2.jsonl" "basesWorkers8x8" & p1=$!
    run_online_then_frozen "${tag}_seer_hybrid_v2_8x8_s2" "${tag}_frozen_seer_hybrid_v2_8x8_s2" \
        "runs/${tag}_seer_hybrid_v2_8x8_s2/experience/${pfx}@seer_hybrid_v2.jsonl" "basesWorkers8x8" & p2=$!
    run_online_then_frozen "${tag}_seer_hybrid_v2_8x8_s3" "${tag}_frozen_seer_hybrid_v2_8x8_s3" \
        "runs/${tag}_seer_hybrid_v2_8x8_s3/experience/${pfx}@seer_hybrid_v2.jsonl" "basesWorkers8x8" & p3=$!
    wait_pids "$p1" "$p2" "$p3"

    # 3) 8B 16x16 hybrid_v2 + TwoBasesWorkers8x8
    run_sweep_if_needed "${tag}_seer_hybrid_v2_16x16" & p1=$!
    run_sweep_if_needed "${tag}_frozen_seer_hybrid_v2_from_v3_16x16" & p2=$!
    wait_pids "$p1" "$p2"

    run_qwen3_twobases "$tag" "$model_id"
}

phase_14b_core() {
    start_and_smoke "Qwen3-14B" "Qwen/Qwen3-14B" 1
    run_qwen3_8x8_seeds_and_transfer "qwen3_14b" "Qwen/Qwen3-14B"
    run_qwen3_melee6 "qwen3_14b" "Qwen/Qwen3-14B"
}

phase_14b_16x16() {
    start_and_smoke "Qwen3-14B" "Qwen/Qwen3-14B" 1
    run_qwen3_16x16 "qwen3_14b" "Qwen/Qwen3-14B"
}

phase_14b() {
    phase_14b_core
    run_qwen3_16x16 "qwen3_14b" "Qwen/Qwen3-14B"
}

phase_32b() {
    local tag="qwen3_32b"
    local model_id="Qwen/Qwen3-32B"
    local pfx="Qwen-Qwen3-32B"
    start_and_smoke "Qwen3-32B" "$model_id" 1

    # 1) Immediate causal rescue of collapsed 32B s1 pool + transfer8b + weak-to-strong 1.7B->32B
    local p1 p2 p3 p4
    run_sweep_if_needed "qwen3_32b_rescue_hybrid_v2_8x8" & p1=$!
    run_sweep_if_needed "qwen3_32b_transfer8b_v3_8x8" & p2=$!
    run_sweep_if_needed "qwen3_32b_transfer8b_hybrid_8x8" & p3=$!
    run_sweep_if_needed "qwen3_32b_transfer1.7b_hybrid_v2_8x8" & p4=$!
    wait_pids "$p1" "$p2" "$p3" "$p4"

    # 2) Complete 3-seed Qwen3-32B s2/s3 for seer_v3 & seer_hybrid
    run_online_then_frozen "${tag}_seer_v3_8x8_s2" "${tag}_frozen_seer_v3_8x8_s2" \
        "runs/${tag}_seer_v3_8x8_s2/experience/${pfx}@seer_v3.jsonl" "basesWorkers8x8" & p1=$!
    run_online_then_frozen "${tag}_seer_v3_8x8_s3" "${tag}_frozen_seer_v3_8x8_s3" \
        "runs/${tag}_seer_v3_8x8_s3/experience/${pfx}@seer_v3.jsonl" "basesWorkers8x8" & p2=$!
    run_online_then_frozen "${tag}_seer_hybrid_8x8_s2" "${tag}_frozen_seer_hybrid_8x8_s2" \
        "runs/${tag}_seer_hybrid_8x8_s2/experience/${pfx}@seer_hybrid.jsonl" "basesWorkers8x8" & p3=$!
    run_online_then_frozen "${tag}_seer_hybrid_8x8_s3" "${tag}_frozen_seer_hybrid_8x8_s3" \
        "runs/${tag}_seer_hybrid_8x8_s3/experience/${pfx}@seer_hybrid.jsonl" "basesWorkers8x8" & p4=$!
    wait_pids "$p1" "$p2" "$p3" "$p4"

    # 3) 3-seed seer_hybrid_v2 on 32B (8x8)
    run_online_then_frozen "${tag}_seer_hybrid_v2_8x8" "${tag}_frozen_seer_hybrid_v2_8x8" \
        "runs/${tag}_seer_hybrid_v2_8x8/experience/${pfx}@seer_hybrid_v2.jsonl" "basesWorkers8x8" & p1=$!
    run_online_then_frozen "${tag}_seer_hybrid_v2_8x8_s2" "${tag}_frozen_seer_hybrid_v2_8x8_s2" \
        "runs/${tag}_seer_hybrid_v2_8x8_s2/experience/${pfx}@seer_hybrid_v2.jsonl" "basesWorkers8x8" & p2=$!
    run_online_then_frozen "${tag}_seer_hybrid_v2_8x8_s3" "${tag}_frozen_seer_hybrid_v2_8x8_s3" \
        "runs/${tag}_seer_hybrid_v2_8x8_s3/experience/${pfx}@seer_hybrid_v2.jsonl" "basesWorkers8x8" & p3=$!
    wait_pids "$p1" "$p2" "$p3"

    # 4) 32B melee6
    run_qwen3_melee6 "$tag" "$model_id"

    # 5) 32B 16x16 + 4-way Copy-vs-Adapt causal ablation
    run_qwen3_16x16 "$tag" "$model_id"
    if pool_has_plans "runs/${tag}_seer_v3_16x16/experience/${pfx}@seer_v3.jsonl" "basesWorkers16x16"; then
        run_sweep_if_needed "qwen3_32b_frozen_seer_v3_16x16" & p1=$!
        run_sweep_if_needed "qwen3_32b_ablate_topk1_16x16" & p2=$!
        run_sweep_if_needed "qwen3_32b_ablate_copy_top1_16x16" & p3=$!
        wait_pids "$p1" "$p2" "$p3"
    fi

    # 6) 32B TwoBasesWorkers8x8
    run_qwen3_twobases "$tag" "$model_id"
}

run_cross_family_8x8() {
    local tag="$1"
    local model_id="$2"
    local pfx="${model_id//\//-}"
    local p1 p2 p3
    run_sweep_if_needed "${tag}_baselines_8x8" & p1=$!
    run_online_then_frozen "${tag}_seer_v3_8x8" "${tag}_frozen_seer_v3_8x8" \
        "runs/${tag}_seer_v3_8x8/experience/${pfx}@seer_v3.jsonl" "basesWorkers8x8" & p2=$!
    run_online_then_frozen "${tag}_seer_hybrid_v2_8x8" "${tag}_frozen_seer_hybrid_v2_8x8" \
        "runs/${tag}_seer_hybrid_v2_8x8/experience/${pfx}@seer_hybrid_v2.jsonl" "basesWorkers8x8" & p3=$!
    wait_pids "$p1" "$p2" "$p3"
}

phase_llama3.1_8b() {
    local model_id="LLM-Research/Meta-Llama-3.1-8B-Instruct"
    local pfx="LLM-Research-Meta-Llama-3.1-8B-Instruct"
    start_and_smoke "$model_id" "$model_id" 0
    run_cross_family_8x8 "llama3.1_8b" "$model_id"

    # Cross-family transfer from Qwen3-8B pool + melee6
    local p1 p2 p3
    run_sweep_if_needed "llama3.1_8b_transfer_qwen8b_v3_8x8" & p1=$!
    run_sweep_if_needed "llama3.1_8b_transfer_qwen8b_hybrid_v2_8x8" & p2=$!
    wait_pids "$p1" "$p2"

    run_sweep_if_needed "llama3.1_8b_baselines_melee6" & p1=$!
    run_online_then_frozen "llama3.1_8b_seer_v3_melee6" "llama3.1_8b_frozen_seer_v3_melee6" \
        "runs/llama3.1_8b_seer_v3_melee6/experience/${pfx}@seer_v3.jsonl" "melee8x8Mixed6" & p2=$!
    run_online_then_frozen "llama3.1_8b_seer_hybrid_v2_melee6" "llama3.1_8b_frozen_seer_hybrid_v2_melee6" \
        "runs/llama3.1_8b_seer_hybrid_v2_melee6/experience/${pfx}@seer_hybrid_v2.jsonl" "melee8x8Mixed6" & p3=$!
    wait_pids "$p1" "$p2" "$p3"
}

phase_qwen2.5_7b() {
    local model_id="Qwen/Qwen2.5-7B-Instruct"
    start_and_smoke "$model_id" "$model_id" 0
    run_cross_family_8x8 "qwen2.5_7b" "$model_id"
}

phase_qwen2.5_32b() {
    local model_id="Qwen/Qwen2.5-32B-Instruct"
    start_and_smoke "$model_id" "$model_id" 0
    run_cross_family_8x8 "qwen2.5_32b" "$model_id"
}

phase_qwen2.5_72b_8x8() {
    local model_id="Qwen/Qwen2.5-72B-Instruct"
    start_and_smoke "$model_id" "$model_id" 0
    run_cross_family_8x8 "qwen2.5_72b" "$model_id"
}

phase_qwen2.5_72b() {
    local model_id="Qwen/Qwen2.5-72B-Instruct"
    local pfx="Qwen-Qwen2.5-72B-Instruct"
    phase_qwen2.5_72b_8x8

    # 72B 16x16 macro + Copy-vs-Adapt
    local p1 p2
    run_sweep_if_needed "qwen2.5_72b_baselines_16x16" & p1=$!
    run_sweep_if_needed "qwen2.5_72b_seer_v3_16x16" & p2=$!
    wait_pids "$p1" "$p2"
    if pool_has_plans "runs/qwen2.5_72b_seer_v3_16x16/experience/${pfx}@seer_v3.jsonl" "basesWorkers16x16"; then
        run_sweep_if_needed "qwen2.5_72b_frozen_seer_hybrid_v2_from_v3_16x16" & p1=$!
        run_sweep_if_needed "qwen2.5_72b_ablate_copy_top1_16x16" & p2=$!
        wait_pids "$p1" "$p2"
    fi
}

dispatch_phase() {
    case "$1" in
        batch1)
            phase_bots
            phase_0.6b
            phase_1.7b
            phase_4b
            phase_8b
            ;;
        batch2)
            phase_14b
            phase_32b
            ;;
        batch3)
            phase_llama3.1_8b
            phase_qwen2.5_7b
            phase_qwen2.5_32b
            phase_qwen2.5_72b
            ;;
        bots)        phase_bots ;;
        0.6b)        phase_0.6b ;;
        1.7b)        phase_1.7b ;;
        4b)          phase_4b ;;
        8b)          phase_8b ;;
        14b)         phase_14b ;;
        14b_core)    phase_14b_core ;;
        14b_16x16)   phase_14b_16x16 ;;
        32b)         phase_32b ;;
        llama3.1_8b) phase_llama3.1_8b ;;
        qwen2.5_7b)  phase_qwen2.5_7b ;;
        qwen2.5_32b)     phase_qwen2.5_32b ;;
        qwen2.5_72b_8x8) phase_qwen2.5_72b_8x8 ;;
        qwen2.5_72b)     phase_qwen2.5_72b ;;
        *)
            echo "Unknown phase: $1" >&2
            exit 1
            ;;
    esac
}

if (( $# == 0 )); then
    set -- batch1 batch2 batch3
fi

for phase in "$@"; do
    echo ""
    echo "########################################################################"
    echo "[overnight] $(date '+%F %T') PHASE: ${phase}"
    echo "########################################################################"
    dispatch_phase "$phase"
done

echo ""
echo "========================================================================"
echo "[overnight] $(date '+%F %T') Requested phases finished: $*"
echo "========================================================================"
