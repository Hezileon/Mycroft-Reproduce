#!/usr/bin/env bash
# ==============================================================================
# check_env.sh — NCCL/DDP 环境自检脚本
#
# 用途：在任何机器上运行前，先执行此脚本检查环境是否满足要求。
#       本地 WSL2 和 V100 集群都应能跑通。
#
# 用法：
#     bash scripts/check_env.sh
#     bash scripts/check_env.sh --verbose   # 输出更多细节
#
# 每个检查项标有状态：
#   [PASS]  通过
#   [WARN]  可用但不是最优（如单卡运行多卡 workload）
#   [FAIL]  不满足要求，必须修复
#   [INFO]  纯信息输出
# ==============================================================================

set -euo pipefail

VERBOSE=false
if [[ "${1:-}" == "--verbose" ]] || [[ "${1:-}" == "-v" ]]; then
    VERBOSE=true
fi

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color
BOLD='\033[1m'

PASS="${GREEN}[PASS]${NC}"
WARN="${YELLOW}[WARN]${NC}"
FAIL="${RED}[FAIL]${NC}"
INFO="${CYAN}[INFO]${NC}"

FAIL_COUNT=0
WARN_COUNT=0

fail() { echo -e "  $FAIL $*"; FAIL_COUNT=$((FAIL_COUNT + 1)); }
warn() { echo -e "  $WARN $*"; WARN_COUNT=$((WARN_COUNT + 1)); }
pass() { echo -e "  $PASS $*"; }
info() { echo -e "  $INFO $*"; }

echo ""
echo -e "${BOLD}=============================================${NC}"
echo -e "${BOLD}  NCCL/DDP Environment Check${NC}"
echo -e "${BOLD}=============================================${NC}"
echo "  Hostname: $(hostname)"
echo "  Date:     $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "  Platform: $(uname -a)"
echo ""

# ---- Conda -----------------------------------------------------------------
echo -e "${BOLD}--- Conda ---${NC}"
CONDA_ACTIVE=false
if [[ -n "${CONDA_PREFIX:-}" ]] && [[ -x "$CONDA_PREFIX/bin/python" ]]; then
    PYTHON="$CONDA_PREFIX/bin/python"
    CONDA_ACTIVE=true
    pass "Conda environment: ${CONDA_DEFAULT_ENV:-"(base)"}"
    info "  Prefix: $CONDA_PREFIX"
    info "  Python: $($PYTHON --version 2>&1)"
elif command -v conda &>/dev/null; then
    info "Conda installed but no environment activated."
    info "  Activate with: conda activate <env_name>"
fi

# ---- Python ----------------------------------------------------------------
echo ""
echo -e "${BOLD}--- Python ---${NC}"
if [[ -z "${PYTHON:-}" ]]; then
    if command -v python3 &>/dev/null; then
        PYTHON="python3"
    elif command -v python &>/dev/null; then
        PYTHON="python"
    else
        fail "Python not found in PATH.  Install Python >= 3.8."
        echo ""
        echo -e "${RED}Aborting: Python is required.${NC}"
        exit 1
    fi
fi

PY_VERSION=$($PYTHON --version 2>&1)
pass "Python: $PY_VERSION"
info "  Path: $(command -v $PYTHON)"
if $CONDA_ACTIVE; then
    info "  Managed by: conda ($CONDA_DEFAULT_ENV)"
fi
PY_MAJOR=$($PYTHON -c "import sys; print(sys.version_info.major)")
PY_MINOR=$($PYTHON -c "import sys; print(sys.version_info.minor)")
if [[ "$PY_MAJOR" -lt 3 ]] || { [[ "$PY_MAJOR" -eq 3 ]] && [[ "$PY_MINOR" -lt 8 ]]; }; then
    fail "Python >= 3.8 required, got $PY_MAJOR.$PY_MINOR"
fi

# ---- PyTorch ---------------------------------------------------------------
echo ""
echo -e "${BOLD}--- PyTorch ---${NC}"
PYTORCH_VER=$($PYTHON -c "import torch; print(torch.__version__)" 2>&1) || {
    fail "PyTorch not installed.  Install: pip install torch"
    echo ""
    echo -e "${RED}Aborting: PyTorch is required.${NC}"
    exit 1
}
pass "PyTorch version: $PYTORCH_VER"

TORCH_MAJOR=$($PYTHON -c "import torch; print(torch.__version__.split('.')[0])")
TORCH_MINOR=$($PYTHON -c "import torch; print(torch.__version__.split('.')[1])")
if [[ "$TORCH_MAJOR" -lt 2 ]]; then
    warn "PyTorch < 2.0 detected.  PyTorch >= 2.0 recommended for best compatibility."
fi

if $VERBOSE; then
    info "PyTorch install path: $($PYTHON -c 'import torch; print(torch.__file__)')"
fi

# ---- CUDA ------------------------------------------------------------------
echo ""
echo -e "${BOLD}--- CUDA ---${NC}"

CUDA_VERSION=$($PYTHON -c "import torch; print(torch.version.cuda)" 2>&1) || {
    warn "Cannot determine CUDA version from PyTorch."
    CUDA_VERSION="unknown"
}
if [[ "$CUDA_VERSION" != "None" ]]; then
    pass "PyTorch CUDA version: $CUDA_VERSION"
else
    warn "PyTorch is CPU-only.  CUDA GPU required for this project."
fi

CUDA_AVAIL=$($PYTHON -c "import torch; print(torch.cuda.is_available())" 2>&1)
if [[ "$CUDA_AVAIL" == "True" ]]; then
    pass "CUDA available: True"
else
    fail "CUDA not available — GPU required for NCCL/DDP."
fi

GPU_COUNT=$($PYTHON -c "import torch; print(torch.cuda.device_count())" 2>&1)
if [[ "$GPU_COUNT" -gt 0 ]]; then
    pass "GPU count: $GPU_COUNT"
    if [[ "$GPU_COUNT" -eq 1 ]]; then
        warn "Single GPU detected.  DDP will work (nproc_per_node=1) but "
        warn "  multi-GPU communication cannot be tested."
    fi
else
    fail "0 GPUs detected."
fi

if $VERBOSE; then
    for i in $(seq 0 $((GPU_COUNT - 1))); do
        GPU_NAME=$($PYTHON -c "import torch; print(torch.cuda.get_device_name($i))")
        GPU_CAP=$($PYTHON -c "import torch; print(torch.cuda.get_device_capability($i))")
        info "GPU $i: $GPU_NAME (compute capability ${GPU_CAP[0]}.${GPU_CAP[1]})"
    done
fi

# ---- NCCL ------------------------------------------------------------------
echo ""
echo -e "${BOLD}--- NCCL ---${NC}"

NCCL_AVAIL=$($PYTHON -c "import torch.distributed as dist; print(dist.is_nccl_available())" 2>&1)
if [[ "$NCCL_AVAIL" == "True" ]]; then
    pass "NCCL available: True"
else
    fail "NCCL not available in PyTorch.  Reinstall with CUDA-enabled PyTorch."
fi

if $VERBOSE; then
    NCCL_VER=$($PYTHON -c "
try:
    import torch
    v = torch.cuda.nccl.version()
    print(f'{v[0]}.{v[1]}.{v[2]}')
except Exception:
    print('unknown')
" 2>&1)
    info "NCCL version (via PyTorch): $NCCL_VER"
fi

# ---- torchrun --------------------------------------------------------------
echo ""
echo -e "${BOLD}--- torchrun ---${NC}"
if command -v torchrun &>/dev/null; then
    TR_PATH=$(command -v torchrun)
    pass "torchrun found: $TR_PATH"
else
    TORCHRUN_PATH=$($PYTHON -c "import torch; from pathlib import Path; print(Path(torch.__file__).parent / 'bin' / 'torchrun')" 2>&1)
    if [[ -x "$TORCHRUN_PATH" ]]; then
        pass "torchrun found: $TORCHRUN_PATH"
    else
        fail "torchrun not found.  Install PyTorch or add its bin/ to PATH."
    fi
fi

# ---- nvidia-smi ------------------------------------------------------------
echo ""
echo -e "${BOLD}--- nvidia-smi ---${NC}"
if command -v nvidia-smi &>/dev/null; then
    pass "nvidia-smi available"
    if $VERBOSE; then
        nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv,noheader | \
            while IFS=, read -r idx name driver mem_total mem_free; do
            info "GPU$idx: $name | driver $driver | mem ${mem_total} (${mem_free} free)"
        done
    fi
else
    warn "nvidia-smi not in PATH — GPU management may be harder to debug"
fi

# ---- NCCL environment variables --------------------------------------------
echo ""
echo -e "${BOLD}--- NCCL Environment Variables ---${NC}"
NCCL_VARS=(
    NCCL_DEBUG
    NCCL_DEBUG_SUBSYS
    NCCL_IB_DISABLE
    NCCL_SOCKET_IFNAME
    NCCL_P2P_DISABLE
    NCCL_PROFILER_PLUGIN
    NCCL_NET
    NCCL_SHM_DISABLE
)

ANY_NCCL_VAR=false
for var in "${NCCL_VARS[@]}"; do
    if [[ -n "${!var:-}" ]]; then
        info "$var=${!var}"
        ANY_NCCL_VAR=true
    fi
done
if ! $ANY_NCCL_VAR; then
    info "No NCCL_* env vars set.  (The run scripts will set them.)"
fi

# ---- Disk space ------------------------------------------------------------
echo ""
echo -e "${BOLD}--- Disk ---${NC}"
RUNS_DIR="$(cd "$(dirname "$0")/../runs" && pwd)"
if [[ -d "$RUNS_DIR" ]]; then
    DISK_AVAIL=$(df -h "$RUNS_DIR" | awk 'NR==2 {print $4}')
    info "Available disk in runs/: $DISK_AVAIL"
else
    warn "runs/ directory not found at $RUNS_DIR"
fi

# ---- PyYAML ----------------------------------------------------------------
echo ""
echo -e "${BOLD}--- Dependencies ---${NC}"
if $PYTHON -c "import yaml" &>/dev/null; then
    pass "PyYAML installed"
else
    warn "PyYAML not installed — workload will try PyTorch's internal parser."
    warn "  Recommended: pip install pyyaml"
fi

# ---- NCCL topology (GPU only, verbose) -------------------------------------
if $VERBOSE && [[ "$GPU_COUNT" -gt 1 ]]; then
    echo ""
    echo -e "${BOLD}--- GPU Topology (nvidia-smi topo -m) ---${NC}"
    if command -v nvidia-smi &>/dev/null; then
        nvidia-smi topo -m 2>/dev/null || info "nvidia-smi topo -m not supported on this system"
    fi
fi

# ---- Summary ---------------------------------------------------------------
echo ""
echo -e "${BOLD}=============================================${NC}"
if [[ "$FAIL_COUNT" -eq 0 ]] && [[ "$WARN_COUNT" -eq 0 ]]; then
    echo -e "  ${GREEN}All checks passed. Environment is ready.${NC}"
elif [[ "$FAIL_COUNT" -eq 0 ]]; then
    echo -e "  ${YELLOW}All required checks passed ($WARN_COUNT warning(s)).${NC}"
    echo "  The harness should still work, but review warnings above."
else
    echo -e "  ${RED}$FAIL_COUNT check(s) FAILED, $WARN_COUNT warning(s).${NC}"
    echo "  Fix the FAIL items above before running workloads."
fi
echo -e "${BOLD}=============================================${NC}"
echo ""

if [[ "$FAIL_COUNT" -gt 0 ]]; then
    exit 1
fi
