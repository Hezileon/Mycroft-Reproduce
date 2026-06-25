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



对，基本就是这个意思，但要加一个限定：

你现在能推进到 80% 的，是“实验基础设施”和“观测 harness”；还没法推进到 80% 的，是“研究结论”。

更具体说：

你现在可以提前完成这些东西：

workload 层：synthetic GPT / Transformer LM，参数可调，能稳定触发 DDP backward。
启动层：本地单卡、torchrun --nproc_per_node=1、未来 V100 多卡，都用同一套启动接口。
配置层：local-quick / v100-base / v100-large 三档模型配置提前写好。
日志层：自动收集 stdout/stderr、NCCL_DEBUG 日志、PyTorch step time、显存占用、环境信息。
Profiler Plugin 层：提前准备编译、加载、输出路径、trace 文件命名规则。
解析层：写好 parser，把 plugin 输出初步整理成 CollOp / ProxyOp / ProxyStep 表格或 JSON。
展示层：提前准备几个脚本，比如统计 collective 数量、duration、rank timeline、step time 对比。

这样你拿到 V100 后，理论上只需要做：

bash scripts/run_ddp.sh v100-base 4
bash scripts/run_ddp.sh v100-large 8
python tools/parse_trace.py runs/xxx
python tools/plot_timeline.py runs/xxx

然后就能出第一批观测结果。

所以它确实接近你说的：

开发前期把“观测基础设施”做到 80%，等有机器后只改参数、适配环境、跑实验。

但我不建议你把它叫“一键安装”。更准确叫：

一键运行实验 harness。

因为安装环境这件事很难完全一键化，尤其是 V100 机器可能涉及：

CUDA 版本；

PyTorch 版本；

NCCL 版本；

driver 版本；

是否能编译 NCCL profiler plugin；

是否有权限设置环境变量；

是否是容器环境；

是否能访问多卡。

所以 repo 里最好提供两层脚本：

第一层是 环境检查脚本：

bash scripts/check_env.sh

检查 CUDA、PyTorch、NCCL、GPU 数量、torch.distributed、plugin 路径。

第二层是 实验运行脚本：

bash scripts/run_local.sh
bash scripts/run_ddp.sh v100-base 4

你真正要追求的是：

环境适配需要少量手动处理；实验启动、日志收集、trace 解析尽量自动化。

最终这个 repo 的定位可以写成：

A portable DDP/NCCL observability harness for testing how much NCCL Profiler Plugin can recover Mycroft-style collective communication traces.

中文就是：

一个可迁移的 DDP/NCCL 可观测性实验框架，用来验证 NCCL Profiler Plugin 能恢复多少 Mycroft 式集合通信 trace。

这就是你现在最值得做的任务。它足够实际，也给后面的研究问题留了入口。

我之前和我老师交流了我对Mycroft的理解和对training端的通讯的认识；
现在到了实际上手部署代码跑实验做demo看成果的时候了；

现在我做实验方面的需求

可以整理成这样：

你的需求是：在本地 5070Ti WSL 上先跑通一个可迁移的分布式训练 pipeline，然后迁移到老师给的 V100 多卡机器上，用来做 NCCL 通讯测试。

我对需求的解读是：你现在的核心目标不是训练一个有用模型，而是搭建一个稳定、可控、可复现的 DDP/NCCL 测试工作流。这个工作流需要满足三点：本地能先验证；V100 多卡能直接迁移；模型规模能逐步放大，从而产生足够明显的 NCCL 通讯。

推荐方案是：先用 synthetic GPT / Transformer LM。它不依赖真实数据集和 tokenizer，输入直接随机生成 token；模型大小可以通过 layers / hidden / heads / seq_len 调节；DDP backward 会稳定触发 NCCL all-reduce，适合观察通信行为。

模型规模分三档：

local-quick:
  layers=4, hidden=512, heads=8, seq_len=256
  用于本地 5070Ti WSL 跑通 pipeline

v100-base:
  layers=12, hidden=768, heads=12, seq_len=512
  接近 GPT-2 small / BERT-base 级别，适合 V100 多卡 NCCL 测试

v100-large:
  layers=24, hidden=1024, heads=16, seq_len=512
  用于放大通讯量，观察 scaling 和 step time

执行路线是：

1. 本地 WSL 单卡跑 synthetic GPT
2. 本地用 torchrun --nproc_per_node=1 跑通 DDP 启动路径
3. 把同一个 repo rsync 到 V100 机器
4. V100 上用 torchrun --nproc_per_node=N 跑多卡 DDP
5. 开 NCCL_DEBUG=INFO / NCCL_DEBUG_SUBSYS=INIT,COLL 看 NCCL 日志
6. 模型从 local-quick 扩到 v100-base，再扩到 v100-large

部署原则是：代码和启动脚本保持同构，CUDA/PyTorch 环境按机器分别适配。
你的本地 5070Ti 可能需要较新的 CUDA/PyTorch；V100 机器可能是 CUDA 11.x 或 12.1 环境。不要强行复制环境，复制 repo 和脚本即可。

最小成功标准是：

本地：
  python 单卡能跑完
  torchrun 单进程 DDP 能跑完

V100：
  多张 GPU 都有显存占用
  torchrun 多进程能正常启动
  step 正常推进
  NCCL 日志能看到初始化和 collective
  step_time 能随模型规模 / GPU 数变化

一句话版本：

我先在本地 5070Ti WSL 上用 synthetic GPT 跑通 PyTorch DDP 训练 pipeline，再把同一套 repo 迁移到 V100 多卡机器上，通过可调模型规模稳定触发 NCCL all-reduce，用于后续通信日志、profiling 和 NCCL 行为分析。


which is OK，但是我还没有明确我到底想做什么；

所以，我希望先把我心中最大的疑惑解决：

比如说，我做这个demo想要解决什么问题——

我是想要用Profiler Plugin复现Mycroft？（这是一个可以的idea，但是这个idea本质是一个偏向本科生毕设的idea，并没有很深入很研究生向）

简单一点，或者说一个当下最直接的目标，我可以说，我只想学习这个一个DDP系统训练时候会涉及到哪些NCCL通讯，然后拿Profiler Plugin验证一下；

那么简单任务和我觉得within my reach的任务都有了，out of my reach的任务呢？


我会先把目标分成三层：可立即完成、能形成展示成果、真正有研究味但可能超出当前能力。核心是帮你找一个“可做 demo”和“能继续往研究延伸”的交界点。

已思考 26s

我觉得你现在最好的定位是：

你不是“复现 Mycroft”，也不是“只跑一个 DDP demo”。
你真正可以做的是：

评估 NCCL Profiler Plugin 到底能把 DDP 训练中的 NCCL 通讯暴露到什么粒度，并判断它距离 Mycroft 式 Coll-level RCA 还差什么。

这个目标很舒服：下限是可跑的 demo，上限是研究问题。

第一层，简单任务：确认 DDP 训练里发生了什么 NCCL 通讯。

问题是：

一个最普通的 PyTorch DDP backward，到底会触发哪些 collective？它们的大小、频率、时序和模型结构是什么关系？

你要观察：

DDP gradient bucket 触发的 all-reduce；

不同模型规模下，collective 数量和通信量怎么变；

不同 GPU 数下，step time / comm time 怎么变；

NCCL_DEBUG 能看到什么，Profiler Plugin 能看到什么。

这个是“学习型 demo”，本科毕设味比较重，但它是必须打的地基。

第二层，within reach：用 Profiler Plugin 做一个“小 Mycroft 观测层”。

问题升级成：

只靠 NCCL Profiler Plugin，不改 NCCL 源码，能否重建 CollOp → ProxyOp → ProxyStep 的层级 trace？

这就开始有价值了。

NCCL 2.23 之后的 profiler plugin API 支持 Group / Coll / P2P / ProxyOp / ProxyStep / ProxyCtrl 等事件，而且事件本身有层级关系：Coll 下面可以挂 ProxyOp，ProxyOp 下面可以挂 ProxyStep。NVIDIA 官方也明确说这个接口是为了低开销收集 NCCL telemetry，并支持第三方 profiler。

所以你可以做：

把每次 collective 记录成一个 CollOp；

把每个 channel / peer / direction 记录成 ProxyOp；

把 ProxyStep 的状态迁移记录下来；

最后输出一个 trace JSON / CSV；

再用脚本画出每个 rank 的 CollOp 时间线。

这已经不只是“我跑通了 DDP”。它变成了：

我把 NCCL 的黑盒拆成了可观察对象。

第三层，真正 out of reach：不是跑通讯，而是解释异常。

Mycroft 的核心问题不是“看到了 NCCL 通讯”，而是：当 collective 卡住、变慢、灰故障时，能不能判断问题发生在 GPU-side、RDMA-side、receiver-side，还是上游 dependency。论文明确说 CCL 像黑盒，缺少内部关键状态，导致可靠性问题发生时很难定位根因。

这里就是你的 stretch goal。

可以拆成四个超出当前 demo 的难点。

第一，语义 gap：Profiler Plugin 给你事件，但不一定直接给你 Mycroft 那种 GPU_ready / RDMA_transmitted / RDMA_done 三个 progress counter。你可能能看到 ProxyStep 状态，但要把它解释成“GPU 已准备多少 chunk、RDMA 发出多少、CQE 完成多少”，需要读 NCCL 源码，甚至可能要 patch NCCL。

第二，全局对齐 gap：单 rank trace 不够。Mycroft 需要跨 rank 对齐同一个 CollOp，然后看谁先慢、谁在等谁。你需要解决 seq id、comm hash、rank、channel、peer、timestamp 对齐。小规模可以手写脚本，大规模会变成系统问题。

第三，异常注入 gap：正常 DDP 只能告诉你通讯长什么样，不能证明你能诊断异常。真正的 RCA 需要注入故障，比如某个 rank compute 变慢、某个进程 sleep、限制网卡带宽、制造 TCP/RDMA 延迟、让某个 rank 提前/延后进入 collective。V100 单机多卡可以做 compute skew，跨机 RDMA/network fault injection 会明显更难。

第四，RCA logic gap：最难的是区分“通信本身慢”和“通信在等上游”。比如 rank 3 的 all-reduce 晚开始，可能是 NCCL 慢，也可能是 rank 3 前面的 backward compute 慢。Mycroft 的研究味就在这里：它用 collective 内部状态和 dependency 来做 root cause analysis，而不是只画 trace。

所以你可以把目标分成三句话。

当前 demo 目标：

我先搭建一个可迁移的 DDP/NCCL workload，用 synthetic GPT 稳定触发 NCCL all-reduce，并收集 NCCL_DEBUG 和 Profiler Plugin trace。

当前研究型目标：

我尝试用 NCCL Profiler Plugin 重建 DDP 通讯中的 CollOp / ProxyOp / ProxyStep 层级，验证官方 profiler API 能恢复多少 Mycroft 所需的 Coll-level observability。

out-of-reach / stretch goal：

我进一步分析 Profiler Plugin 相比 Mycroft 缺失哪些状态语义、跨 rank 对齐能力和异常 RCA 能力，并用少量 fault injection 证明这些 gap 的存在。

我建议你最后不要把题目定成“复现 Mycroft”。

更好的题目是：

Can NCCL Profiler Plugin Recover Mycroft-style Collective Communication Observability for DDP Training?

中文就是：

NCCL Profiler Plugin 能在多大程度上恢复 Mycroft 式集合通信可观测性？

这个题目有三个好处：能做出 demo；能和 Mycroft 对齐；即使最后做不到完整 RCA，也能产出明确结论。

我感觉你给我提的这个建议是所谓的,除发电能够在拖大程度上恢复mycraft的可观问题。这是一个很好的问题。那么这问题的推进呢,会需要我,因为我肯定是要有一个repo,但问题是在我只有单机的设备,还没有跨机的多卡这个集群之前,我能够把这个问题去推进到什么程度。



这个问题可以先收缩成一句话：在没有跨机多卡之前，你仍然可以推进“观测能力验证”，但不能完整推进“分布式 RCA 验证”。我会按单机单卡、单机多进程、未来多卡三档给你划边界。

已思考 16s

可以推进到 “观测系统雏形 + 单机可验证的能力边界”。
但不能推进到完整 Mycroft 式结论，因为 Mycroft 的关键价值在 跨 rank / 跨 flow / 网络慢点定位。

你现在可以把问题拆成三档。

第一档：你现在本地 5070Ti 单卡就能做。

目标是：把实验 repo、workload、日志格式、Profiler Plugin 加载路径全部搭好。

你可以完成：

synthetic GPT / Transformer LM 训练脚本；
python train.py 单卡训练；
torchrun --nproc_per_node=1 train.py 跑通 DDP 启动路径；
NCCL 初始化日志收集；
Profiler Plugin 编译、加载、输出文件验证；
trace parser 初版；
统一的实验配置系统：local-quick / v100-base / v100-large；
统一输出目录：runs/<date>/<config>/logs + traces + metrics。

这一步的研究价值不在结果，而在 把后面所有实验的地基做扎实。

但要注意：单卡 world_size=1 基本不能验证真实 NCCL 通信行为。
它只能验证启动链路、代码可迁移性、plugin 是否能被加载。真实 all-reduce、proxy op、跨 rank 时序，至少需要 2 张 GPU。

第二档：如果你能拿到“单机多卡 V100”，即使没有跨机，也已经很有价值。

目标是：验证 Profiler Plugin 能恢复 DDP 里的 CollOp / ProxyOp / ProxyStep 层级。

NCCL Profiler Plugin 的事件类型里确实包括 collective event、proxy operation event、proxy step event、proxy control event；官方说明它用于收集 NCCL telemetry，并暴露 collective、P2P、proxy progress 等事件。 Google 的 CoMMA 文档也把它描述为可以收集 collective、proxy operations 和 data transfers timing 的接口。

所以单机多卡已经可以做：

DDP backward 触发 all-reduce；
记录每个 rank 的 CollOp；
记录每个 collective 下的 channel / peer / direction；
观察不同模型规模下 all-reduce 数量、大小、时间；
对齐 rank 间同一个 collective；
画出 rank-level timeline；
做简单异常注入，比如让某个 rank 在 backward 前 sleep，观察 collective start time 被拖后。

这已经能回答一个很好的中期问题：

在单机多卡 DDP 中，Profiler Plugin 能否恢复 Mycroft 所需的 CollOp-level 和部分 Flow-level 可观测性？

这个问题是 within reach。

第三档：没有跨机之前，暂时不能严肃验证的部分。

这些是 out of reach：

RDMA 传输路径：单机多卡主要是 PCIe / NVLink / SHM / P2P，不是跨机 RDMA。
NIC / QP / path-level flow：Mycroft 强调同一个 CollOp 内不同 flow 可能走不同 NIC/path；这需要跨机多网卡环境。
真实网络慢点定位：比如某条链路慢、某个 RNIC 慢、某个 receiver-side 慢，单机无法证明。
Mycroft 三计数器完整复现：GPU_ready / RDMA_transmitted / RDMA_done 这种语义不一定能直接从 Profiler Plugin 拿到，可能需要读源码或 patch NCCL。
分布式 RCA：跨节点时间戳对齐、rank 间传播依赖、flow-level culprit 定位，都需要多机环境。

所以你现在不能说：

“我复现了 Mycroft。”

但你可以说：

“我建立了一个 Mycroft-style observability prototype，并在单机多卡上验证 Profiler Plugin 能恢复哪些层级，哪些必须依赖跨机 RDMA 或 NCCL 内部插桩。”

这个表述更稳。

我建议你的 repo 目标就定成四个 milestone。

M1：本地单卡 repo readiness。

完成标准：

python train.py --config local-quick 能跑；
torchrun --nproc_per_node=1 train.py --config local-quick 能跑；
日志、metrics、config、输出目录稳定；
Profiler Plugin 能被加载或至少构建完成。

M2：单机多卡 DDP observability。

完成标准：

V100 上 torchrun --nproc_per_node=4/8 能跑；
每个 rank 有 trace；
能看到 all-reduce；
能统计 collective count / size / duration；
能按 rank 画 timeline。

M3：Mycroft mapping。

完成标准：

把 Profiler Plugin 的事件映射到：

CollOp-level：一次 collective；
Flow-level：channel / peer / direction；
Step-level：ProxyStep 状态；
missing fields：哪些 Mycroft 需要但 plugin 没直接提供。

M4：gap demonstration。

完成标准：

做 1-2 个简单异常注入：

rank compute skew：某个 rank sleep；
模型规模扩大：通信时间上升；
bucket size 调整：collective 数量变化。

然后观察 Profiler Plugin 能解释什么，不能解释什么。

你现在最适合推进到这个程度：

在单卡本地完成 repo 和 instrumentation skeleton；在单机多卡 V100 完成 CollOp / ProxyOp / ProxyStep trace 验证；把跨机 RDMA 和完整 RCA 留作 stretch goal。

一句话总结：

你当前阶段的目标不是证明 Mycroft，而是构建一个可迁移的 NCCL observability harness；等拿到 V100 多卡后，用它验证 Profiler Plugin 能恢复多少 Mycroft-style 可观测性。

所以你的意思是我差不多可以把这个相当于可以我现在可以做的工作是把一个repo里面这个可观测的所有的,大部分的基础设施都准备好,所以等到我有了,我做开发之前我就可以比如说调几个参数,稍微改几行代码,然后我就可以直接得到我的观测结果。差不多是你跟我可以把这个任务推进到80%,但是还差一个一键安装的程度,是这个意思吗?

把我的快速达成的80%的目标的具体是什么告诉我？

或者说，我的任务是？我的任务对应我代码上的部署的仓库的需求是？为了达成这个需求我需要完成的指标是？


我把它压成一个可执行定义：你的 80% 目标应该是“机器一到，实验可以立刻跑；数据一出，parser 可以立刻吃；图表和结论模板可以立刻生成”。

已思考 18s

对。你的 快速达成的 80% 目标 可以定义成：

搭建一个可迁移的 DDP/NCCL 可观测性实验仓库，使你在本地先完成 workload、启动、日志、trace、解析、报告框架；等拿到 V100 多卡机器后，只需要适配环境和调整参数，就能直接产生 NCCL 通讯观测结果。

它的核心产物不是论文结论，而是一个 实验 harness。

1. 你的任务是什么？

你的任务可以写成一句话：

构建一个 portable DDP/NCCL observability harness，用 synthetic GPT 触发稳定的 DDP all-reduce，通过 NCCL_DEBUG 和 NCCL Profiler Plugin 收集通信 trace，并把结果整理成 Mycroft-style 的 CollOp / Flow / Step 观测结构。

拆开看，有三层任务。

第一层：训练 workload

你要有一个 synthetic GPT / Transformer LM，不依赖真实数据集，不依赖 tokenizer，能通过参数控制通信量。

目标是稳定触发：

forward
loss
backward
DDP gradient all-reduce
optimizer step

第二层：实验运行系统

你要有统一脚本，在本地和 V100 上用同一套命令跑。

例如：

python train.py --config local-quick
torchrun --nproc_per_node=1 train.py --config local-quick
torchrun --nproc_per_node=4 train.py --config v100-base
torchrun --nproc_per_node=8 train.py --config v100-large

第三层：观测和分析系统

每次 run 都自动保存：

config
环境信息
stdout / stderr
NCCL_DEBUG 日志
step_time
loss
显存信息
Profiler Plugin trace
parsed trace
summary report

最后你能回答：

这次 DDP 训练触发了哪些 NCCL collective？它们的数量、大小、duration、rank 间时序是什么？Profiler Plugin 能恢复哪些 Mycroft-style 层级？

2. 这个 repo 的需求是什么？

这个仓库应该叫：

DDP/NCCL Observability Harness

它需要满足 5 个需求。

需求 A：workload 可控

必须支持三档配置：

local-quick:
  layers: 4
  hidden: 512
  heads: 8
  seq_len: 256

v100-base:
  layers: 12
  hidden: 768
  heads: 12
  seq_len: 512

v100-large:
  layers: 24
  hidden: 1024
  heads: 16
  seq_len: 512

还要支持调整：

batch_size
steps
warmup_steps
bucket_cap_mb
dtype
world_size
fault injection
需求 B：启动方式同构

本地和 V100 不能写两套完全不同的代码。

本地：

python train.py --config local-quick
torchrun --nproc_per_node=1 train.py --config local-quick

V100：

torchrun --nproc_per_node=4 train.py --config v100-base
torchrun --nproc_per_node=8 train.py --config v100-large

脚本可以不同，但训练入口要统一。

需求 C：日志自动收集

每次实验自动生成：

runs/<timestamp>_<config>/
  config.yaml
  env.json
  rank0.stdout.log
  rank1.stdout.log
  nccl.rank0.log
  nccl.rank1.log
  metrics.csv
  trace.raw/
  trace.parsed/
  summary.md

你不应该手动到处复制日志。

需求 D：Profiler Plugin 可接入

仓库里要有：

third_party/profiler_plugin/ 或 plugin/
scripts/build_plugin.sh
scripts/run_with_plugin.sh

即使你本地单卡暂时看不到有价值的 ProxyOp，也要把加载路径、环境变量、输出文件规则准备好。

需求 E：trace parser 和 report 可复用

你要提前写好：

tools/parse_nccl_debug.py
tools/parse_plugin_trace.py
tools/summarize_run.py
tools/plot_timeline.py

本地没有真实多卡 trace 时，可以先用 mock trace / sample trace 测试 parser 的数据结构。

3. 为了达成这个需求，你需要完成哪些指标？

我建议用三组指标：本地指标、repo 工程指标、V100 验收指标。

4. 本地 5070Ti 阶段的完成指标

这是你现在就可以完成的 80% 主体。

指标 1：单卡训练可跑

完成标准：

python train.py --config local-quick

能跑完 20-100 step。

输出：

loss 正常下降或稳定
step_time 正常记录
显存使用正常记录
metrics.csv 生成
指标 2：DDP 启动路径可跑

完成标准：

torchrun --nproc_per_node=1 train.py --config local-quick

能跑完。

意义：

它验证你的代码已经进入 torch.distributed / DDP 路径。
虽然 world size = 1 不代表真实通信，但启动方式已经和 V100 同构。

指标 3：实验目录自动生成

每次 run 都生成：

runs/<run_id>/
  config.yaml
  env.json
  metrics.csv
  logs/

env.json 至少包括：

python version
torch version
cuda version
nccl version
gpu name
world size
rank
hostname
git commit
指标 4：NCCL 日志路径准备好

即使本地 world size = 1，脚本也要支持：

NCCL_DEBUG=INFO
NCCL_DEBUG_SUBSYS=INIT,COLL

并把日志保存到 run 目录。

指标 5：Profiler Plugin 接入框架准备好

完成标准：

bash scripts/build_plugin.sh
bash scripts/run_with_plugin.sh local-quick 1

至少能做到：

plugin 能编译，或失败时输出明确诊断
运行脚本能设置 plugin 相关环境变量
trace 输出路径固定
parser 能处理空 trace / mock trace / sample trace
指标 6：parser 数据模型确定

你要提前定义 parsed trace 的目标 schema：

{
  "run_id": "...",
  "rank": 0,
  "coll_ops": [
    {
      "seq": 12,
      "op": "all_reduce",
      "count": 123456,
      "datatype": "fp32",
      "start_us": 1000,
      "end_us": 1500,
      "duration_us": 500,
      "proxy_ops": [
        {
          "channel": 0,
          "peer": 1,
          "direction": "send",
          "steps": []
        }
      ]
    }
  ]
}

这一步非常关键。
你先把“你希望看到什么”规定好，后面拿到真实 trace 才不会乱。

5. V100 阶段的验收指标

这部分是机器到手后完成的 20% 关键验证。

指标 1：多卡 DDP 正常运行

完成标准：

torchrun --nproc_per_node=4 train.py --config v100-base

能跑完。

看到：

每张 GPU 有显存占用
每个 rank 有日志
step 正常推进
无 NCCL hang
指标 2：NCCL collective 可见

完成标准：

NCCL 日志或 plugin trace 里能看到：

all-reduce
rank
count / size
datatype
duration 或时间戳
指标 3：模型规模变化能反映到通信观测

跑：

v100-base
v100-large

你应该能看到：

参数更多
gradient 更大
all-reduce 通信量更大
step_time 变化
collective duration 变化
指标 4：GPU 数变化能反映到通信观测

跑：

--nproc_per_node=2
--nproc_per_node=4
--nproc_per_node=8

你应该能看到：

rank 数变化
NCCL topology / rings 变化
collective 时间变化
per-rank timeline 变化
指标 5：Profiler Plugin 能映射到 Mycroft-style 层级

你最终要产出一张 mapping 表：

Mycroft 抽象	Profiler Plugin 是否能恢复	你的证据
CollOp-level	能 / 部分能	all-reduce event
Flow-level	部分能	channel / peer / direction
Chunk / Step-level	部分能 / 不确定	ProxyStep
GPU_ready	不一定能	需要源码语义
RDMA_transmitted	不一定能	可能缺少直接 counter
RDMA_done	不一定能	可能缺少 CQE 语义
Cross-rank RCA	部分能	需要时间戳对齐
Cross-node RDMA RCA	暂不能	需要跨机环境

这张表就是你的 demo 最有研究味的结果。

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

