# NCCL/DDP Observability Harness 需求报告

## 1. 我的需求：我要做什么任务

我需要做一个可迁移的 DDP/NCCL 可观测性实验 repo，用来提前准备本机实验基础设施，并在未来拿到 V100 多卡机器后快速跑出 NCCL 通信观测结果。

当前目标是先在本机完成一个最小可用的实验 harness：

* 能运行一个 toy GPT / Transformer DDP workload；
* 能通过统一脚本启动本地单卡实验；
* 能自动创建 run 目录并保存日志、配置、环境信息和 step metrics；
* 能通过配置文件切换 local / V100 不同实验规模；
* 能初步汇总实验结果；
* 未来可以接入 NCCL Profiler Plugin，用于恢复 CollOp / ProxyOp / ProxyStep 级别的通信 trace。

这个 repo 的定位是：

A portable DDP/NCCL observability harness for testing how much NCCL Profiler Plugin can recover Mycroft-style collective communication traces.

当前优先级是完成 “可运行、可迁移、可扩展” 的基础设施。先不追求完整跨机、多卡、Profiler Plugin、复杂可视化和一键安装。

## 2. 我的实现 Todo List

### 2.1 建立 repo 结构

创建如下目录结构：

```text
nccl-observability-harness/
  configs/
    local_quick.yaml
    v100_base.yaml
    v100_large.yaml

  scripts/
    run_local.sh
    run_ddp.sh
    check_env.sh

  workloads/
    train_toy_gpt.py

  tools/
    summarize_run.py

  runs/
    .gitkeep

  README.md
```

### 2.2 实现配置文件

先实现三个配置：

* `configs/local_quick.yaml`：本机快速 smoke test；
* `configs/v100_base.yaml`：未来 V100 多卡基础实验；
* `configs/v100_large.yaml`：未来 V100 较大规模实验。

配置至少包含：

```yaml
model:
  vocab_size: 32000
  seq_len: 256
  hidden_size: 512
  num_layers: 4
  num_heads: 8

train:
  batch_size: 2
  steps: 20
  lr: 0.0003

runtime:
  mixed_precision: false
```

### 2.3 实现 toy GPT / Transformer workload

文件：`workloads/train_toy_gpt.py`

要求：

* 支持 `argparse`；
* 支持读取 yaml config；
* 支持 `torchrun --nproc_per_node=1`；
* 支持 `torch.distributed.init_process_group("nccl")`；
* 单卡也走 distributed 逻辑；
* 使用 PyTorch 实现一个简单 GPT-like / Transformer LM；
* 训练循环包含 forward、backward、optimizer step；
* 每个 step 记录：

  * step id；
  * forward time；
  * backward time；
  * optimizer time；
  * total step time；
  * CUDA memory allocated；
* metrics 写入 `metrics.jsonl`。

本地应能运行：

```bash
torchrun --nproc_per_node=1 workloads/train_toy_gpt.py --config configs/local_quick.yaml
```

### 2.4 实现本地运行脚本

文件：`scripts/run_local.sh`

功能：

* 接收 config 路径；
* 自动创建 run 目录；
* run 目录格式：

```text
runs/<timestamp>_<config_name>/
  stdout.log
  stderr.log
  env.txt
  metrics.jsonl
  config.yaml
```

* 复制 config 到 run 目录；
* 导出基本 NCCL 环境变量，例如：

```bash
NCCL_DEBUG=INFO
```

* 调用 `torchrun --nproc_per_node=1`；
* stdout / stderr 重定向到 run 目录；
* workload 的 metrics 写到 run 目录。

目标命令：

```bash
bash scripts/run_local.sh configs/local_quick.yaml
```

### 2.5 实现未来多卡运行脚本

文件：`scripts/run_ddp.sh`

功能：

* 接收 config 路径和 GPU 数量；
* 使用 `torchrun --nproc_per_node=<num_gpus>`；
* 复用 `run_local.sh` 的 run 目录、日志、配置保存逻辑；
* 暂时只支持单机多卡；
* 跨机参数后续再扩展。

目标命令：

```bash
bash scripts/run_ddp.sh configs/v100_base.yaml 4
```

### 2.6 实现环境检查脚本

文件：`scripts/check_env.sh`

检查内容：

```bash
python -c "import torch; print(torch.__version__)"
python -c "import torch; print(torch.version.cuda)"
python -c "import torch; print(torch.cuda.is_available())"
python -c "import torch; print(torch.cuda.device_count())"
python -c "import torch.distributed as dist; print(dist.is_nccl_available())"
nvidia-smi
which torchrun
```

目标命令：

```bash
bash scripts/check_env.sh
```

### 2.7 实现 run 结果汇总脚本

文件：`tools/summarize_run.py`

功能：

* 读取 `runs/<run_id>/metrics.jsonl`；
* 输出：

  * average step time；
  * p50 step time；
  * p90 step time；
  * max step time；
  * average forward time；
  * average backward time；
  * average optimizer time；
  * max CUDA memory；
  * total runtime。

目标命令：

```bash
python tools/summarize_run.py runs/<run_id>
```

### 2.8 编写极简 README

README 只需要覆盖：

```bash
# 1. Check environment
bash scripts/check_env.sh

# 2. Run local smoke test
bash scripts/run_local.sh configs/local_quick.yaml

# 3. Summarize result
python tools/summarize_run.py runs/<run_id>

# 4. Future V100 usage
bash scripts/run_ddp.sh configs/v100_base.yaml 4
```

## 3. MVP 验收标准

MVP 完成后，以下三条命令必须稳定跑通：

```bash
bash scripts/check_env.sh
bash scripts/run_local.sh configs/local_quick.yaml
python tools/summarize_run.py runs/<latest_run>
```

跑完后，`runs/<latest_run>/` 中应至少包含：

```text
stdout.log
stderr.log
env.txt
metrics.jsonl
config.yaml
```

只要这三条命令稳定工作，这个 repo 的最小可用版就成立。

