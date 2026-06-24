# NCCL/DDP Observability Harness

A portable DDP/NCCL observability harness for testing how much NCCL Profiler Plugin
can recover Mycroft-style collective communication traces.

**Current status**: MVP — single-node, single/multi-GPU DDP workload with per-step
metrics, NCCL env var management, and config-driven experiment switching.

---

## 0. Project Structure

```
nccl-observability-harness/
├── configs/                  # Experiment configuration files
│   ├── local_quick.yaml      # Local single-GPU smoke test
│   ├── v100_base.yaml        # 4-GPU V100 experiment
│   └── v100_large.yaml       # 8-GPU V100 experiment
├── scripts/                  # Run orchestration
│   ├── check_env.sh          # Environment validation
│   ├── run_local.sh          # Single-GPU launcher
│   └── run_ddp.sh            # Multi-GPU launcher (single-node)
├── workloads/                # Training workloads
│   └── train_toy_gpt.py      # Toy GPT DDP workload
├── tools/                    # Analysis tools
│   └── summarize_run.py      # Metrics summary
├── runs/                     # Experiment output (one subdir per run)
└── README.md
```

Each run produces:

```
runs/20250624_143000_local_quick/
├── config.yaml           # Copy of the experiment config
├── env.txt               # Full environment snapshot
├── conda_env.yaml        # Conda environment spec (for cluster rebuild)
├── requirements.txt      # pip requirements (lightweight alternative)
├── stdout.log            # Training output (rank 0)
├── stderr.log            # Error output
└── metrics.jsonl         # Per-step metrics (JSON Lines)
```

---

## 1. Environment Setup

### 1.1 Local (WSL2) — create a new conda env from your nightly

```bash
# Clone and enter the project
cd /home/hezi/26spring/nccl-training/nccl-observability-harness

# Create a fresh env by cloning your working nightly
conda create -n nccl-harness --clone nightly

# Activate it
conda activate nccl-harness

# Install PyTorch with CUDA support (if not already in nightly)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install the one extra dependency
pip install pyyaml
```

### 1.2 Local (WSL2) — verify everything works

```bash
# Full environment check
bash scripts/check_env.sh

# Verbose check (shows GPU model, NCCL version, disk space)
bash scripts/check_env.sh --verbose
```

### 1.3 V100 Cluster — rebuild from a run's snapshot

```bash
# Option A: From conda env export (preferred, preserves exact versions)
conda env create -f runs/<run_id>/conda_env.yaml
conda activate <env_name>

# Option B: From pip requirements (faster on NFS-mounted $HOME)
conda create -n nccl-harness python=3.10
conda activate nccl-harness
pip install -r runs/<run_id>/requirements.txt
```

### 1.4 V100 Cluster — verify before running

```bash
# Standard check
bash scripts/check_env.sh

# Verbose — shows GPU topology (NVLink connections)
bash scripts/check_env.sh --verbose

# Check GPU interconnect topology directly
nvidia-smi topo -m

# List GPUs with memory
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
```

---

## 2. Running Experiments (Local — Single GPU)

### 2.1 Quick smoke test

```bash
# Run the minimal workload (~2 minutes on RTX 5060)
bash scripts/run_local.sh configs/local_quick.yaml
```

### 2.2 Run with verbose setup output

```bash
bash scripts/run_local.sh configs/local_quick.yaml --verbose
```

### 2.3 Override NCCL debug level for a single run

```bash
NCCL_DEBUG=TRACE bash scripts/run_local.sh configs/local_quick.yaml
```

### 2.4 Create and run a custom config

```bash
# Copy an existing config as starting point
cp configs/local_quick.yaml configs/my_experiment.yaml

# Edit it (change steps, batch_size, model size, etc.)
vim configs/my_experiment.yaml

# Run it
bash scripts/run_local.sh configs/my_experiment.yaml
```

---

## 3. Running Experiments (V100 Cluster — Multi GPU)

### 3.1 Pre-flight checks

```bash
# Always run this first on a new cluster
bash scripts/check_env.sh --verbose

# Confirm GPU count matches expectations
python -c "import torch; print(f'{torch.cuda.device_count()} GPUs detected')"

# Check GPU topology (NVLink / PCIe connections matter for NCCL performance)
nvidia-smi topo -m
```

### 3.2 Run with 4 GPUs

```bash
bash scripts/run_ddp.sh configs/v100_base.yaml 4
```

### 3.3 Run with 8 GPUs

```bash
bash scripts/run_ddp.sh configs/v100_large.yaml 8
```

### 3.4 Run with verbose NCCL debugging (first multi-GPU run)

```bash
# Override the config's NCCL_DEBUG level temporarily
NCCL_DEBUG=INFO bash scripts/run_ddp.sh configs/v100_base.yaml 4
```

### 3.5 If communication hangs — diagnostic commands

```bash
# Full NCCL trace (very verbose — use for hang debugging)
NCCL_DEBUG=TRACE NCCL_DEBUG_SUBSYS=ALL bash scripts/run_ddp.sh configs/v100_base.yaml 4

# Check if the network interface is correct
ip addr show
# Then set in config: nccl.socket_ifname: <correct_interface>

# Check if NCCL_IB_DISABLE should be 0 (if InfiniBand is available)
ibstat 2>/dev/null || echo "No InfiniBand detected"
```

---

## 4. Viewing Results

### 4.1 List all past runs

```bash
python tools/summarize_run.py --list
```

### 4.2 Summarize a specific run

```bash
python tools/summarize_run.py runs/<run_id>
```

### 4.3 Summarize with per-step breakdown

```bash
python tools/summarize_run.py runs/<run_id> --all
```

### 4.4 Summarize as JSON (for scripting)

```bash
python tools/summarize_run.py runs/<run_id> --json
```

### 4.5 Inspect raw logs

```bash
# View training output
cat runs/<run_id>/stdout.log

# View errors (should be empty if run succeeded)
cat runs/<run_id>/stderr.log

# View per-step metrics
cat runs/<run_id>/metrics.jsonl

# View the config that was used
cat runs/<run_id>/config.yaml

# View environment at run time
cat runs/<run_id>/env.txt
```

### 4.6 Quick comparison of two runs

```bash
# Compare summary stats side by side
python tools/summarize_run.py runs/<run_a> --json > /tmp/a.json
python tools/summarize_run.py runs/<run_b> --json > /tmp/b.json
diff <(jq . /tmp/a.json) <(jq . /tmp/b.json)
```

---

## 5. Config Reference

### 5.1 All config keys

```yaml
model:
  vocab_size: 32000     # Vocabulary size (only affects embedding table)
  seq_len: 256            # Sequence length (tokens per sample)
  hidden_size: 512        # Transformer hidden dimension
  num_layers: 4           # Number of transformer blocks
  num_heads: 8            # Attention heads (hidden_size must be divisible)
  dropout: 0.1            # Dropout rate

train:
  batch_size: 2           # Micro batch size per GPU
  steps: 20               # Total training steps
  lr: 0.0003              # Learning rate (AdamW)
  grad_clip: 1.0          # Gradient clipping threshold
  log_interval: 1         # Log every N steps to stdout

runtime:
  mixed_precision: false  # FP16 autocast (enable on V100 for Tensor Core)
  num_workers: 0          # DataLoader workers (0 = main process loads)
  seed: 42                # Random seed for reproducibility
  cuda_graphs: false      # CUDA graphs (keep false for compatibility)

nccl:                     # Each key → NCCL_<KEY> env var at runtime
  debug: INFO             # NCCL_DEBUG: INFO | WARN | TRACE
  debug_subsys: INIT      # NCCL_DEBUG_SUBSYS: INIT,GRAPH,TUNING,NET,...
  ib_disabled: 1          # NCCL_IB_DISABLE: 1 = no InfiniBand
  socket_ifname: lo       # NCCL_SOCKET_IFNAME: lo (local) | eth0 | ib0
  p2p_disable: 0          # NCCL_P2P_DISABLE: 0 = allow P2P

# profiler:               # UNCOMMENT when NCCL Profiler Plugin .so is ready
#   plugin_path: /path/to/libnccl_profiler_plugin.so
#   trace_dir: traces
```

### 5.2 Config quick reference

| Config | GPUs | Steps | Hidden | Layers | Heads | FP16 | Purpose |
|--------|------|-------|--------|--------|-------|------|---------|
| `local_quick.yaml` | 1 | 20 | 512 | 4 | 8 | No | ~2 min smoke test |
| `v100_base.yaml` | 4 | 100 | 768 | 6 | 12 | Yes | ~5 min multi-GPU |
| `v100_large.yaml` | 8 | 200 | 1024 | 8 | 16 | Yes | ~10 min trace gen |

---

## 6. Troubleshooting

### 6.1 Environment problems

```bash
# "NCCL not available" → PyTorch installed without CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu121

# "RANK environment variable not set" → you ran with python, not torchrun
# Use: bash scripts/run_local.sh ...  (script handles torchrun for you)

# "torchrun not found" → PyTorch bin/ not in PATH
python -m torch.distributed.run --nproc_per_node=1 workloads/train_toy_gpt.py --config configs/local_quick.yaml
```

### 6.2 Multi-GPU problems

```bash
# GPUs not visible
python -c "import torch; print(torch.cuda.device_count())"

# NCCL communication hang → check network interface
NCCL_DEBUG=INFO bash scripts/run_ddp.sh configs/v100_base.yaml 4

# Wrong network interface → edit config or override
NCCL_SOCKET_IFNAME=eth0 bash scripts/run_ddp.sh configs/v100_base.yaml 4

# InfiniBand available but disabled → enable in config
# Set: nccl.ib_disabled: 0   and   nccl.socket_ifname: ib0

# Check firewall blocks (torchrun uses random port in 29500-39500 range)
# If behind firewall, set a fixed port:
MASTER_PORT=29500 bash scripts/run_ddp.sh configs/v100_base.yaml 4
```

### 6.3 OOM (Out of Memory)

```bash
# Symptom: "CUDA out of memory" in stderr.log

# Fix 1: Reduce batch size (edit config or create a copy)
cp configs/v100_base.yaml configs/v100_base_small_batch.yaml
# Then change: train.batch_size: 4  (was 8)

# Fix 2: Reduce model size
# Change: model.hidden_size: 512   (was 768)
# Change: model.num_layers: 4      (was 6)

# Fix 3: Reduce sequence length
# Change: model.seq_len: 256       (was 512)
```

### 6.4 Run failed — what to check

```bash
# 1. Check the error log
cat runs/<run_id>/stderr.log

# 2. Compare environment between working and failing runs
diff runs/<working_run>/env.txt runs/<failing_run>/env.txt

# 3. Re-run with verbose output
bash scripts/run_local.sh configs/local_quick.yaml --verbose
```

---

## 7. NCCL Profiler Plugin (Future)

When the `.so` plugin is available, enable it by uncommenting in your config:

```yaml
profiler:
  plugin_path: /path/to/libnccl_profiler_plugin.so
  trace_dir: traces
```

Then run as normal — the run script automatically:

1. Sets `NCCL_PROFILER_PLUGIN` and `NCCL_PROFILER_PLUGIN_FILE`
2. Creates `<run_dir>/traces/` for trace output
3. No changes needed in the workload code

To verify the plugin was loaded:

```bash
grep -i profiler runs/<run_id>/stdout.log
```

---

## 8. Compact Cheatsheet

```bash
# ── Setup ──────────────────────────────────────────────
conda create -n nccl-harness --clone nightly
conda activate nccl-harness
pip install pyyaml
bash scripts/check_env.sh --verbose

# ── Local single-GPU ───────────────────────────────────
bash scripts/run_local.sh configs/local_quick.yaml
python tools/summarize_run.py --list
python tools/summarize_run.py runs/<run_id>

# ── V100 multi-GPU ─────────────────────────────────────
bash scripts/check_env.sh --verbose
nvidia-smi topo -m
bash scripts/run_ddp.sh configs/v100_base.yaml 4
bash scripts/run_ddp.sh configs/v100_large.yaml 8
NCCL_DEBUG=INFO bash scripts/run_ddp.sh configs/v100_base.yaml 4

# ── Custom experiment ──────────────────────────────────
cp configs/local_quick.yaml configs/my_experiment.yaml
vim configs/my_experiment.yaml
bash scripts/run_local.sh configs/my_experiment.yaml
python tools/summarize_run.py runs/<run_id> --all

# ── Debug ──────────────────────────────────────────────
cat runs/<run_id>/stderr.log
cat runs/<run_id>/metrics.jsonl | tail -5
NCCL_DEBUG=TRACE bash scripts/run_local.sh configs/local_quick.yaml
python tools/summarize_run.py runs/<run_id> --json | python -m json.tool
```
