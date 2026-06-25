# Project Progress Tracker

> 最后更新：2026-06-24
>
> 使用方式：完成一项，把 `[ ]` 改成 `[x]`，记录日期和备注。

---

## 0. 项目定位

**A portable DDP/NCCL observability harness** — 用 synthetic GPT 触发稳定的 DDP all-reduce，通过 NCCL_DEBUG 和 NCCL Profiler Plugin 收集通信 trace，验证 Profiler Plugin 能在多大程度上恢复 Mycroft-style 的 CollOp / ProxyOp / ProxyStep 层级可观测性。

**80% 目标**：机器一到，实验可以立刻跑；数据一出，parser 可以立刻吃；图表和结论模板可以立刻生成。

---

## 1. 总体进度

| 模块 | 完成度 | 状态 |
|------|--------|------|
| Project skeleton | 100% | ✅ |
| Config files | 60% | ⚠️ 参数偏差 |
| Workload (train_toy_gpt.py) | 70% | ⚠️ 缺 warmup/bucket/fault injection |
| Run scripts (local + ddp) | 85% | ⚠️ 缺 per-rank NCCL log |
| Environment check | 100% | ✅ |
| Metrics collection | 90% | ⚠️ env.txt → env.json |
| Summarize tool | 90% | ✅ |
| Profiler Plugin integration | 15% | ❌ 只有 config 占位 |
| Trace parser | 0% | ❌ 未开始 |
| Trace schema | 0% | ❌ 未开始 |
| Visualization | 0% | ❌ 未开始 |
| README / Docs | 95% | ✅ |

---

## 2. 已完成的项

### 2.1 Project Skeleton ✅

- [x] `configs/` — 三个 YAML 配置文件
- [x] `scripts/` — check_env.sh, run_local.sh, run_ddp.sh
- [x] `workloads/` — train_toy_gpt.py
- [x] `tools/` — summarize_run.py
- [x] `runs/` — .gitkeep
- [x] `README.md` — 命令参考手册

### 2.2 Workload ✅

- [x] `workloads/train_toy_gpt.py` (500 lines)
- [x] argparse + YAML config 加载
- [x] `torch.distributed.init_process_group("nccl")` 初始化
- [x] DDP wrapper (单卡也走 distributed 路径)
- [x] Toy GPT model (Pre-LN, causal attention, GELU FFN)
- [x] RandomTokenDataset (synthetic, 不依赖真实数据)
- [x] Per-step metrics: forward_ms, backward_ms, optimizer_ms, total_ms, cuda_memory
- [x] metrics 写入 `metrics.jsonl`
- [x] GradScaler 支持 mixed precision
- [x] `_validate_config()` 启动时校验必填字段

### 2.3 Run Scripts ✅

- [x] `scripts/run_local.sh` — 单卡启动
- [x] `scripts/run_ddp.sh` — 多卡启动 (--nproc_per_node=N)
- [x] 自动创建 `runs/<timestamp>_<config>/` 目录
- [x] 自动复制 config.yaml 到 run 目录
- [x] 自动保存 env.txt 环境快照
- [x] 自动导出 conda_env.yaml 和 requirements.txt
- [x] 从 config 的 `nccl:` 段自动注入 NCCL_* 环境变量
- [x] Python 解析优先使用 conda 环境
- [x] 失败时打印 stderr 尾部

### 2.4 Environment Check ✅

- [x] `scripts/check_env.sh` — 完整自检
- [x] Conda 环境检测
- [x] Python 版本检测
- [x] PyTorch 版本检测 (>= 2.0 警告)
- [x] CUDA 可用性检测
- [x] GPU 数量 / 型号检测 (verbose 模式)
- [x] NCCL 可用性检测
- [x] torchrun 路径检测
- [x] nvidia-smi 检测
- [x] NCCL 环境变量检测
- [x] 磁盘空间检测
- [x] --verbose 模式 (GPU 拓扑、NCCL 版本)
- [x] PASS/WARN/FAIL 分级输出 + 彩色终端

### 2.5 Analysis Tools ✅

- [x] `tools/summarize_run.py` — 结果汇总
- [x] 平均 / p50 / p90 / p95 / max step time
- [x] 平均 forward / backward / optimizer time
- [x] Max CUDA memory
- [x] Loss 初值 / 终值 / delta
- [x] 百分比 breakdown (fwd/bwd/opt)
- [x] `--json` JSON 输出
- [x] `--all` 逐 step 明细表
- [x] `--list` 列出所有历史 run

### 2.6 Documentation ✅

- [x] README 包含完整命令参考
- [x] 环境搭建命令 (conda create/clone, pip install)
- [x] 本地运行命令
- [x] V100 集群运行命令
- [x] 结果查看命令
- [x] Config 参考
- [x] Troubleshooting
- [x] Compact cheatsheet

---

## 3. 未完成 / 待修正的项

### 3.1 Config 参数偏差 ⚠️

| Config | Spec 要求 | 当前实际 | 需修改 |
|--------|-----------|----------|--------|
| `v100_base` | **layers=12** | layers=6 | `num_layers: 6` → `12` |
| `v100_large` | **layers=24** | layers=8 | `num_layers: 8` → `24` |

- [ ] 修正 `configs/v100_base.yaml` 的 `num_layers`
- [ ] 修正 `configs/v100_large.yaml` 的 `num_layers`

### 3.2 Workload 缺失功能 ⚠️

- [ ] **`warmup_steps`** — 前 N 步不计入 metrics，排除 GPU warmup 抖动
  - 需改：config 增加 `train.warmup_steps` 字段
  - 需改：`train_toy_gpt.py` 训练循环跳过 warmup 步的 metrics 记录

- [ ] **`bucket_cap_mb`** — 控制 DDP gradient bucket 大小
  - 需改：config 增加 `train.bucket_cap_mb` 字段
  - 需改：`train_toy_gpt.py` 中 `DDP(model, bucket_cap_mb=...)`

- [ ] **`fault injection`** — rank compute skew 支持
  - 需改：config 增加 `fault:` 段 (可选)
  - 需改：训练循环在指定 step/rank 插入 `time.sleep()` 或空循环

- [ ] **per-rank NCCL 日志分离** — 每个 rank 的 NCCL_DEBUG 输出保存到独立文件
  - 需改：workload 内根据 rank 重定向 NCCL 日志
  - 或改：run script 设置 `NCCL_DEBUG_FILE=/path/to/nccl.rank%d.log`

- [ ] **`dtype` 可切换** — fp32 / fp16 / bf16 显式选择
  - 需改：config `runtime.dtype: "fp32"` 替代 `mixed_precision: bool`
  - 需改：workload 内根据 dtype 选择 autocast 类型

### 3.3 Run 输出格式 ⚠️

- [ ] **`env.json`** — 结构化环境信息（替代 `env.txt`）
  - python version, torch version, cuda version, nccl version
  - GPU name, world size, hostname, git commit
  - 需新增：workload 启动时生成 `env.json`

- [ ] **trace 目录结构** — `traces/raw/` + `traces/parsed/`
  - 需改：run script 创建目录
  - 需改：profiler plugin 输出路径指向 `traces/raw/`

### 3.4 Profiler Plugin 接入 ❌

- [ ] **`scripts/build_plugin.sh`** — 编译 NCCL Profiler Plugin
  - 检测 NCCL 源码路径
  - 编译 `.so`
  - 输出编译状态诊断

- [ ] **`scripts/run_with_plugin.sh`** — 带 plugin 启动实验
  - 设置 `NCCL_PROFILER_PLUGIN` 环境变量
  - 设置 `NCCL_PROFILER_PLUGIN_FILE`
  - 创建 trace 输出目录

- [ ] **plugin 路径约定** — config 中 `profiler.plugin_path` 生效
  - 当前只有注释占位，run script 不会真的 export

### 3.5 Trace Parser ❌

- [ ] **Trace Schema 定义** — CollOp / ProxyOp / ProxyStep 数据结构
  ```json
  {
    "run_id": "...",
    "rank": 0,
    "coll_ops": [{
      "seq": 12,
      "op": "all_reduce",
      "count": 123456,
      "datatype": "fp32",
      "start_us": 1000,
      "end_us": 1500,
      "duration_us": 500,
      "proxy_ops": [{
        "channel": 0,
        "peer": 1,
        "direction": "send",
        "steps": []
      }]
    }]
  }
  ```

- [ ] **`tools/parse_nccl_debug.py`** — 解析 NCCL_DEBUG 日志
  - 提取 collective 类型、大小、时间
  - 输出 CollOp JSON

- [ ] **`tools/parse_plugin_trace.py`** — 解析 Profiler Plugin trace
  - 读取 plugin 二进制/文本输出
  - 映射到 CollOp / ProxyOp / ProxyStep
  - 输出 schema-defined JSON

### 3.6 Visualization ❌

- [ ] **`tools/plot_timeline.py`** — Rank timeline 图
  - 输入：parsed trace JSON
  - 输出：per-rank 时间线图 (matplotlib 或 plotly)

- [ ] **Summary report 模板** — `summary.md` 自动生成
  - 嵌入关键统计 + Mycroft mapping 表

### 3.7 Mycroft Mapping 表 ❌

- [ ] 建立 Profiler Plugin → Mycroft 能力映射表：

| Mycroft 抽象 | Profiler Plugin 能否恢复 | 证据 |
|-------------|------------------------|------|
| CollOp-level | ? | 待验证 |
| Flow-level (channel/peer/direction) | ? | 待验证 |
| Chunk / Step-level (ProxyStep) | ? | 待验证 |
| GPU_ready counter | ? | 需源码语义 |
| RDMA_transmitted counter | ? | 可能缺少直接 counter |
| RDMA_done counter | ? | 可能缺少 CQE 语义 |
| Cross-rank RCA | ? | 需要时间戳对齐 |
| Cross-node RDMA RCA | ? | 需要跨机环境 |

---

## 4. 里程碑进度

### M1: Local Single-GPU Repo Readiness

**目标**: 本地单卡跑通全流程，repo 结构稳定。

| 指标 | 状态 |
|------|------|
| `python train_toy_gpt.py --config local_quick` 单卡跑通 | [ ] 待验证 |
| `bash scripts/run_local.sh configs/local_quick.yaml` 跑通 | [ ] 待验证 |
| run 目录自动生成 (config + env + metrics + logs) | [x] 代码就绪 |
| `python tools/summarize_run.py runs/<run>` 输出统计 | [x] 代码就绪 |
| `bash scripts/check_env.sh` PASS | [ ] 待验证 |
| Config 参数与 spec 一致 | [ ] 待修正 |

### M2: Multi-GPU DDP Observability (需要 V100)

**目标**: V100 上多卡 DDP 跑通，NCCL collective 可见。

| 指标 | 状态 |
|------|------|
| `bash scripts/run_ddp.sh v100_base 4` 跑通 | [ ] 需要 V100 |
| 每张 GPU 有显存占用 | [ ] 需要 V100 |
| NCCL 日志能看到 all-reduce | [ ] 需要 V100 |
| 统计数据: collective count / size / duration | [ ] parser 待写 |
| Per-rank timeline 可画 | [ ] plot 脚本待写 |

### M3: Mycroft Mapping

**目标**: Profiler Plugin 事件映射到 Mycroft-style 层级。

| 指标 | 状态 |
|------|------|
| Profiler Plugin 编译成功 | [ ] build 脚本待写 |
| Plugin 加载 + trace 文件生成 | [ ] 需要 V100 |
| Parser 输出 CollOp / ProxyOp / ProxyStep JSON | [ ] parser 待写 |
| Mapping 表有实际数据 | [ ] 需要 V100 trace |

### M4: Gap Demonstration (Stretch)

**目标**: 注入异常，验证 Profiler Plugin 能/不能诊断什么。

| 指标 | 状态 |
|------|------|
| Fault injection 支持 (rank compute skew) | [ ] workload 待改 |
| 模型规模扩大 → 通信时间上升 → 可观测 | [ ] 需要 V100 |
| bucket_cap_mb 调整 → collective 数量变化 → 可观测 | [ ] workload 待改 |
| Gap analysis: Profiler Plugin 缺少什么 | [ ] 需要 V100 trace |

---

## 5. 下一步行动 (优先级排序)

### 立即可以做 (不需要 V100)

1. **[ ] 修正 config 参数** — v100_base layers=12, v100_large layers=24
2. **[ ] 加 `warmup_steps`** — config + workload 训练循环
3. **[ ] 加 `bucket_cap_mb`** — config + DDP 初始化
4. **[ ] `env.txt` → `env.json`** — 结构化环境快照
5. **[ ] 定义 trace schema** — CollOp / ProxyOp / ProxyStep JSON schema
6. **[ ] 写 `tools/parse_nccl_debug.py`** — 解析 NCCL_DEBUG 日志
7. **[ ] 写 `tools/parse_plugin_trace.py`** — 解析 plugin trace (先用 mock 测试)
8. **[ ] 写 `tools/plot_timeline.py`** — rank timeline 图
9. **[ ] 写 `scripts/build_plugin.sh`** — plugin 编译脚本
10. **[ ] 本地跑通全流程验证** — `run_local.sh` → `summarize_run.py`

### V100 到手后

11. **[ ] `bash scripts/check_env.sh --verbose`** — 集群环境自检
12. **[ ] `bash scripts/run_ddp.sh v100_base 4`** — 多卡首跑
13. **[ ] 验证 NCCL collective 可见**
14. **[ ] 加载 Profiler Plugin 跑实验**
15. **[ ] 填充 Mycroft Mapping 表**

---

## 6. 文件清单

```
nccl-observability-harness/
├── configs/
│   ├── local_quick.yaml          [⚠️ 需验证参数]
│   ├── v100_base.yaml            [❌ layers 需改为 12]
│   └── v100_large.yaml           [❌ layers 需改为 24]
├── scripts/
│   ├── check_env.sh              [✅]
│   ├── run_local.sh              [✅]
│   ├── run_ddp.sh                [✅]
│   ├── build_plugin.sh           [❌ 不存在]
│   └── run_with_plugin.sh        [❌ 不存在]
├── workloads/
│   └── train_toy_gpt.py          [⚠️ 缺 warmup/bucket/fault]
├── tools/
│   ├── summarize_run.py          [✅]
│   ├── parse_nccl_debug.py       [❌ 不存在]
│   ├── parse_plugin_trace.py     [❌ 不存在]
│   └── plot_timeline.py          [❌ 不存在]
├── runs/
│   └── .gitkeep                  [✅]
└── README.md                     [✅]
```
