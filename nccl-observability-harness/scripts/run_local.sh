#!/usr/bin/env bash
# ==============================================================================
# run_local.sh — 本地单卡实验启动脚本
#
# 用途：在单 GPU 机器上运行 NCCL/DDP 实验的最小封装。
#       自动创建 run 目录、保存配置/环境/日志/metrics。
#
# 用法：
#     bash scripts/run_local.sh configs/local_quick.yaml
#     bash scripts/run_local.sh configs/local_quick.yaml --verbose
#
# 输出目录结构：
#     runs/<timestamp>_<config_name>/
#       config.yaml          复制的配置文件
#       env.txt              完整环境变量快照
#       stdout.log           训练输出（含 per-step 日志）
#       stderr.log           错误输出
#       metrics.jsonl        per-step 指标（由 workload 写入）
# ==============================================================================

set -euo pipefail

# ---- Resolve project root --------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Resolve Python interpreter (prefer active conda env)
if [[ -n "${CONDA_PREFIX:-}" ]] && [[ -x "$CONDA_PREFIX/bin/python" ]]; then
    PYTHON="$CONDA_PREFIX/bin/python"
elif command -v python3 &>/dev/null; then
    PYTHON=python3
elif command -v python &>/dev/null; then
    PYTHON=python
else
    echo "Error: Python not found in PATH"
    exit 1
fi

# ---- Parse arguments -------------------------------------------------------
CONFIG_PATH=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verbose|-v)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --help|-h)
            echo "Usage: bash scripts/run_local.sh <config.yaml> [--verbose]"
            echo ""
            echo "Run a local single-GPU DDP experiment."
            echo ""
            echo "Arguments:"
            echo "  <config.yaml>   Path to config file (e.g. configs/local_quick.yaml)"
            echo "  --verbose, -v    Print extra diagnostics during setup"
            exit 0
            ;;
        *)
            if [[ -z "$CONFIG_PATH" ]]; then
                CONFIG_PATH="$1"
            else
                echo "Error: unexpected argument: $1"
                echo "Usage: bash scripts/run_local.sh <config.yaml> [--verbose]"
                exit 1
            fi
            shift
            ;;
    esac
done

if [[ -z "$CONFIG_PATH" ]]; then
    echo "Error: config file required."
    echo "Usage: bash scripts/run_local.sh <config.yaml> [--verbose]"
    exit 1
fi

# Resolve config path (relative to cwd or absolute)
if [[ "$CONFIG_PATH" = /* ]]; then
    CONFIG_ABS="$CONFIG_PATH"
else
    CONFIG_ABS="$(pwd)/$CONFIG_PATH"
fi

if [[ ! -f "$CONFIG_ABS" ]]; then
    echo "Error: config file not found: $CONFIG_ABS"
    exit 1
fi

VERBOSE=false
for arg in "${EXTRA_ARGS[@]}"; do
    [[ "$arg" == "--verbose" || "$arg" == "-v" ]] && VERBOSE=true
done

# ---- Create run directory --------------------------------------------------
CONFIG_NAME=$(basename "$CONFIG_PATH" .yaml)
TIMESTAMP=$(date -u +"%Y%m%d_%H%M%S")
RUN_NAME="${TIMESTAMP}_${CONFIG_NAME}"
RUN_DIR="$PROJECT_ROOT/runs/$RUN_NAME"

mkdir -p "$RUN_DIR"

echo ""
echo "=============================================="
echo "  NCCL Observability Harness — Local Run"
echo "=============================================="
echo "  Config:      $CONFIG_PATH"
echo "  Run dir:     $RUN_DIR"
echo "  Timestamp:   $TIMESTAMP (UTC)"
echo "=============================================="
echo ""

# ---- Copy config to run directory ------------------------------------------
cp "$CONFIG_ABS" "$RUN_DIR/config.yaml"
echo "[setup] Config copied to $RUN_DIR/config.yaml"

# ---- Dump environment ------------------------------------------------------
env > "$RUN_DIR/env.txt"
echo "[setup] Environment dumped to $RUN_DIR/env.txt"

# Dump conda environment for reproducibility on other machines
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    conda env export --no-builds > "$RUN_DIR/conda_env.yaml" 2>/dev/null && \
        echo "[setup] Conda env exported to $RUN_DIR/conda_env.yaml" || true
    # Also save a pip requirements.txt as lightweight alternative
    $PYTHON -m pip freeze > "$RUN_DIR/requirements.txt" 2>/dev/null && \
        echo "[setup] pip freeze saved to $RUN_DIR/requirements.txt" || true
fi

# ---- Extract NCCL settings from config -------------------------------------
# We use a minimal Python helper to extract nccl.* keys from YAML.
# This avoids depending on yq or other external tools.
NCCL_DEBUG=$($PYTHON -c "
import sys; sys.path.insert(0, '$SCRIPT_DIR/../workloads')
from train_toy_gpt import _load_yaml
cfg = _load_yaml('$CONFIG_ABS')
nccl = cfg.get('nccl', {})
for k, v in nccl.items():
    print(f'{k.upper()}={v}')
" 2>/dev/null) || true

if [[ -n "$NCCL_DEBUG" ]]; then
    while IFS='=' read -r key value; do
        [[ -z "$key" ]] && continue
        export "NCCL_${key}"="$value"
        echo "[setup] NCCL_${key}=${value}"
    done <<< "$NCCL_DEBUG"
fi

# ---- Profiler plugin (future) ----------------------------------------------
if $VERBOSE; then
    HAS_PROFILER=$($PYTHON -c "
import sys; sys.path.insert(0, '$SCRIPT_DIR/../workloads')
from train_toy_gpt import _load_yaml
cfg = _load_yaml('$CONFIG_ABS')
print(cfg.get('profiler', {}).get('plugin_path', ''))
" 2>/dev/null) || HAS_PROFILER=""
    if [[ -n "$HAS_PROFILER" ]]; then
        echo "[setup] NCCL_PROFILER_PLUGIN=$HAS_PROFILER"
        echo "[setup]   (profiler plugin will be activated)"
    else
        echo "[setup] No profiler plugin configured (set profiler.plugin_path in config)"
    fi
fi

# ---- Build torchrun command ------------------------------------------------
WORKLOAD="$PROJECT_ROOT/workloads/train_toy_gpt.py"
if [[ ! -f "$WORKLOAD" ]]; then
    echo "Error: workload script not found: $WORKLOAD"
    exit 1
fi

echo "[setup] Workload: $WORKLOAD"
echo "[setup] Starting torchrun (nproc_per_node=1)..."
echo ""

# ---- Run -------------------------------------------------------------------
set +e  # Temporarily allow failure so we can capture exit code

torchrun \
    --nproc_per_node=1 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port=$((29500 + RANDOM % 10000)) \
    "$WORKLOAD" \
    --config "$CONFIG_ABS" \
    --metrics-dir "$RUN_DIR" \
    > "$RUN_DIR/stdout.log" \
    2> "$RUN_DIR/stderr.log"

EXIT_CODE=$?
set -e

# ---- Report result ---------------------------------------------------------
echo ""
if [[ "$EXIT_CODE" -eq 0 ]]; then
    echo "=============================================="
    echo "  Run completed successfully."
    echo "=============================================="
    echo "  Run dir: $RUN_DIR"
    echo ""
    echo "  Contents:"
    echo "    config.yaml         — experiment configuration"
    echo "    env.txt             — environment snapshot"
    echo "    stdout.log          — training output"
    echo "    stderr.log          — error output"
    echo "    metrics.jsonl       — per-step metrics"
    echo ""
    echo "  Summarize:"
    echo "    python tools/summarize_run.py $RUN_DIR"
    echo "=============================================="
else
    echo "=============================================="
    echo "  Run FAILED with exit code $EXIT_CODE."
    echo "=============================================="
    echo "  Check stderr for details:"
    echo "    cat $RUN_DIR/stderr.log"
    echo ""
    echo "  Last 20 lines of stderr:"
    echo "  ----------------------------------------"
    tail -20 "$RUN_DIR/stderr.log" 2>/dev/null || true
    echo "  ----------------------------------------"
    echo "=============================================="
fi

exit "$EXIT_CODE"
