#!/usr/bin/env bash
# ==============================================================================
# run_ddp.sh — 多卡 DDP 实验启动脚本（单机多卡）
#
# 用途：在单机多 GPU 环境（如 4×V100）上运行 DDP 实验。
#       与 run_local.sh 的区别仅在于 --nproc_per_node=N。
#
# 用法：
#     bash scripts/run_ddp.sh configs/v100_base.yaml 4
#     bash scripts/run_ddp.sh configs/v100_large.yaml 8 --verbose
#
# 前置条件：
#     1. 所有 GPU 在同一台机器上（单节点）
#     2. GPU 之间可通过 NVLink / PCIe 通信
#     3. NCCL 环境变量在 config 中配置
#
# 输出目录结构：与 run_local.sh 相同（见 runs/<timestamp>_<config_name>/）
#
# 注意事项（迁移到 V100 前必读）：
#     - 首次运行前先执行: bash scripts/check_env.sh
#     - 检查 GPU 互联拓扑: nvidia-smi topo -m
#     - 如果通信 hang，尝试: NCCL_DEBUG=INFO bash scripts/run_ddp.sh ... 4
#     - 目前仅支持单机多卡，多机跨节点后续扩展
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
NUM_GPUS=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verbose|-v)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --help|-h)
            echo "Usage: bash scripts/run_ddp.sh <config.yaml> <num_gpus> [--verbose]"
            echo ""
            echo "Run a multi-GPU DDP experiment on a single node."
            echo ""
            echo "Arguments:"
            echo "  <config.yaml>   Path to config file (e.g. configs/v100_base.yaml)"
            echo "  <num_gpus>      Number of GPUs to use (must be <= available GPUs)"
            echo "  --verbose, -v    Print extra diagnostics during setup"
            echo ""
            echo "Examples:"
            echo "  bash scripts/run_ddp.sh configs/v100_base.yaml 4"
            echo "  bash scripts/run_ddp.sh configs/v100_large.yaml 8"
            exit 0
            ;;
        *)
            if [[ -z "$CONFIG_PATH" ]]; then
                CONFIG_PATH="$1"
            elif [[ -z "$NUM_GPUS" ]]; then
                NUM_GPUS="$1"
            else
                echo "Error: unexpected argument: $1"
                echo "Usage: bash scripts/run_ddp.sh <config.yaml> <num_gpus> [--verbose]"
                exit 1
            fi
            shift
            ;;
    esac
done

if [[ -z "$CONFIG_PATH" ]]; then
    echo "Error: config file required."
    echo "Usage: bash scripts/run_ddp.sh <config.yaml> <num_gpus> [--verbose]"
    exit 1
fi

if [[ -z "$NUM_GPUS" ]]; then
    echo "Error: number of GPUs required."
    echo "Usage: bash scripts/run_ddp.sh <config.yaml> <num_gpus> [--verbose]"
    exit 1
fi

if ! [[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: num_gpus must be a positive integer, got: $NUM_GPUS"
    exit 1
fi

# Resolve config path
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

# ---- Pre-flight checks -----------------------------------------------------
AVAILABLE_GPUS=$($PYTHON -c "import torch; print(torch.cuda.device_count())" 2>/dev/null) || AVAILABLE_GPUS=0
if [[ "$NUM_GPUS" -gt "$AVAILABLE_GPUS" ]]; then
    echo "Error: requested $NUM_GPUS GPUs but only $AVAILABLE_GPUS available."
    echo "  Check with: python -c 'import torch; print(torch.cuda.device_count())'"
    exit 1
fi

echo ""
echo "=============================================="
echo "  NCCL Observability Harness — DDP Run"
echo "=============================================="
echo "  Config:      $CONFIG_PATH"
echo "  GPUs:        $NUM_GPUS (available: $AVAILABLE_GPUS)"
echo "  Mode:        single-node, multi-GPU"
echo "=============================================="

# ---- GPU info (verbose mode) -----------------------------------------------
if $VERBOSE; then
    echo ""
    echo "  GPU Details:"
    for i in $(seq 0 $((NUM_GPUS - 1))); do
        GPU_NAME=$($PYTHON -c "import torch; print(torch.cuda.get_device_name($i))")
        GPU_MEM=$($PYTHON -c "import torch; print(torch.cuda.get_device_properties($i).total_mem // (1024**2))")
        echo "    GPU $i: $GPU_NAME (${GPU_MEM} MiB)"
    done
    echo ""
    if command -v nvidia-smi &>/dev/null; then
        echo "  GPU Topology:"
        nvidia-smi topo -m 2>/dev/null | head -$((NUM_GPUS + 2)) || true
    fi
fi

echo ""

# ---- Create run directory --------------------------------------------------
CONFIG_NAME=$(basename "$CONFIG_PATH" .yaml)
TIMESTAMP=$(date -u +"%Y%m%d_%H%M%S")
RUN_NAME="${TIMESTAMP}_${CONFIG_NAME}_${NUM_GPUS}gpu"
RUN_DIR="$PROJECT_ROOT/runs/$RUN_NAME"

mkdir -p "$RUN_DIR"

echo "[setup] Run dir: $RUN_DIR"
echo "[setup] Timestamp: $TIMESTAMP (UTC)"

# ---- Copy config to run directory ------------------------------------------
cp "$CONFIG_ABS" "$RUN_DIR/config.yaml"
echo "[setup] Config copied to $RUN_DIR/config.yaml"

# ---- Dump environment ------------------------------------------------------
env > "$RUN_DIR/env.txt"
echo "[setup] Environment dumped to $RUN_DIR/env.txt"

# Dump conda environment for reproducibility on cluster
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    conda env export --no-builds > "$RUN_DIR/conda_env.yaml" 2>/dev/null && \
        echo "[setup] Conda env exported to $RUN_DIR/conda_env.yaml" || true
    $PYTHON -m pip freeze > "$RUN_DIR/requirements.txt" 2>/dev/null && \
        echo "[setup] pip freeze saved to $RUN_DIR/requirements.txt" || true
fi

# Also write a run_info.txt with key details for future reference
cat > "$RUN_DIR/run_info.txt" << EOF
Run:        $RUN_NAME
Config:     $CONFIG_PATH
GPUs:       $NUM_GPUS
Timestamp:  $TIMESTAMP (UTC)
Hostname:   $(hostname)
User:       $(whoami)
EOF
echo "[setup] Run info written to $RUN_DIR/run_info.txt"

# ---- Extract NCCL settings from config -------------------------------------
NCCL_VARS=$($PYTHON -c "
import sys; sys.path.insert(0, '$SCRIPT_DIR/../workloads')
from train_toy_gpt import _load_yaml
cfg = _load_yaml('$CONFIG_ABS')
nccl = cfg.get('nccl', {})
for k, v in nccl.items():
    print(f'{k.upper()}={v}')
" 2>/dev/null) || true

if [[ -n "$NCCL_VARS" ]]; then
    while IFS='=' read -r key value; do
        [[ -z "$key" ]] && continue
        export "NCCL_${key}"="$value"
        echo "[setup] NCCL_${key}=${value}"
    done <<< "$NCCL_VARS"
fi

# ---- Profiler plugin (future) ----------------------------------------------
if $VERBOSE; then
    HAS_PROFILER=$($PYTHON -c "
import sys; sys.path.insert(0, '$SCRIPT_DIR/../workloads')
from train_toy_gpt import _load_yaml
cfg = _load_yaml('$CONFIG_ABS')
prof = cfg.get('profiler', {})
if prof.get('plugin_path'):
    print(prof['plugin_path'])
" 2>/dev/null) || HAS_PROFILER=""
    if [[ -n "$HAS_PROFILER" ]]; then
        TRACE_DIR="${RUN_DIR}/$($PYTHON -c "
import sys; sys.path.insert(0, '$SCRIPT_DIR/../workloads')
from train_toy_gpt import _load_yaml; cfg = _load_yaml('$CONFIG_ABS')
print(cfg['profiler'].get('trace_dir', 'traces'))
" 2>/dev/null)"
        mkdir -p "$TRACE_DIR"
        export NCCL_PROFILER_PLUGIN="$HAS_PROFILER"
        export NCCL_PROFILER_PLUGIN_FILE="$TRACE_DIR/trace_%h_%p.bin"
        echo "[setup] NCCL_PROFILER_PLUGIN=$HAS_PROFILER"
        echo "[setup] Trace output dir: $TRACE_DIR"
    else
        echo "[setup] No profiler plugin configured"
    fi
fi

# ---- Multi-GPU specific NCCL tuning ---------------------------------------
# For >1 GPU, set a few safe defaults unless already specified
if [[ "$NUM_GPUS" -gt 1 ]]; then
    # Ensure we don't accidentally use remote GPUs (single-node only for now)
    export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
    echo "[setup] Multi-GPU mode ($NUM_GPUS GPUs) — NCCL will use real communication"
fi

# ---- Build torchrun command ------------------------------------------------
WORKLOAD="$PROJECT_ROOT/workloads/train_toy_gpt.py"
if [[ ! -f "$WORKLOAD" ]]; then
    echo "Error: workload script not found: $WORKLOAD"
    exit 1
fi

echo "[setup] Workload: $WORKLOAD"
echo "[setup] Starting torchrun (nproc_per_node=$NUM_GPUS)..."
echo ""

# ---- Run -------------------------------------------------------------------
set +e

torchrun \
    --nproc_per_node="$NUM_GPUS" \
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
    echo "    run_info.txt        — run metadata"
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
    echo ""
    echo "  Troubleshooting checklist:"
    echo "    1. Check stderr:    cat $RUN_DIR/stderr.log"
    echo "    2. Re-run with verbose NCCL:"
    echo "       NCCL_DEBUG=INFO bash scripts/run_ddp.sh $CONFIG_PATH $NUM_GPUS"
    echo "    3. Check GPU topology: nvidia-smi topo -m"
    echo "    4. Verify NCCL version: python -c 'import torch; print(torch.cuda.nccl.version())'"
    echo ""
    echo "  Last 20 lines of stderr:"
    echo "  ----------------------------------------"
    tail -20 "$RUN_DIR/stderr.log" 2>/dev/null || true
    echo "  ----------------------------------------"
    echo "=============================================="
fi

exit "$EXIT_CODE"
