# RSI_muti_infra (`ibench`)

## 10 道跨平台 Infra 任务

[题目与评分说明](docs/infra10.md) · [模型横评配置](configs/jobs/infra10.toml) · [NVIDIA、沐曦、昇腾参考解自检](configs/jobs/infra10-check.toml)

6 道算子题覆盖归约、融合、量化、旋转位置编码、矩阵乘法和分页访存。4 道开放题分别优化变长预填充、MoE、带 KV 状态的多步解码和显存受限的词表投影。可先离线预览单题。

```bash
PYTHONPATH=src python3 -m ibench run -f configs/jobs/infra10.toml --task system/moe_top2 --plan
```

## 同题跨硬件评测 Agent 和模型

用一份配置选择任务、目标机器、Agent 和模型。默认[横评示例](configs/jobs/compare.toml)固定 RMSNorm 和 OpenCode，让 DeepSeek、Qwen、Claude 各自在 RTX 4090、A100、A800 上独立做题。每个组合保留独立的提交、硬件记录、成绩和轨迹。

[横评指南与执行流程](docs/comparison.md) · [节点配置](configs/targets.nvidia.toml) · [新增任务](docs/task_authoring_guide.md) · [原双 Agent 三卡实验](docs/nvidia_jobs.md)

```bash
export PYTHONPATH="$PWD/src"
# 离线查看全部 9 次试验或其中 1 次
python3 -m ibench run -f configs/jobs/compare.toml --plan
python3 -m ibench run -f configs/jobs/compare.toml --target a100 --model ds --plan
# CPU 自检，无需模型或 GPU
python3 -m ibench run -f configs/jobs/smoke.toml
# 对一份完整提交独立评分，可用 --targets 指定多个节点
python3 -m ibench verify --task kernel/rmsnorm_residual_fused --target local_cpu \
  --submission benchmarks/kernel/rmsnorm_residual_fused/workspace
```

正式运行前按指南配置真实硬件和模型服务。支持 OpenCode、Codex、Claude Code 和自定义 CLI，模型可用性由对应 CLI 和服务商决定。打开 `runs/<job>/report.md` 查看按任务、Agent、模型和硬件分组的结果。

## 框架概览

**`RSI_muti_infra` (`ibench`)** 是一个参考 **Terminal-Bench (`Harbor`)** 与 **GPU MODE (`KernelBot` / `popcorn-cli`)** 设计的**跨异构硬件平台（NVIDIA、沐曦 MetaX、华为昇腾 Ascend 等）AI-Infra Agent 能力评测与自进化（RSI, Recursive Self-Improvement）开发框架**。

它覆盖 **算子优化（Kernel）**、**有状态 KV Cache 优化（KV Cache）** 与 **多模块/引擎级联合优化（Joint Optimization）**，通过“**极简核心引擎（零第三方包强依赖）+ 正交沙箱运行时 + 薄层硬件插件 + 自包含任务目录契约**”的三层解耦设计，支持先用轻量底座跑通闭环，再按需渐进扩展各类国产硬件与大规模题库。

---

## 核心特性

- **本地服务器与云算力实例双栖（`{Local, SSH} × {Docker, Process}` 2×2 正交运行时）**
  - **纯本地测评**：可直接在**本地物理 Linux 服务器**或**个人开发机（如 RTX 4060 Laptop）**上运行，无需任何云厂商绑定或外网依赖。
  - **内网集群 & 云算力实例测评**：通过标准 OpenSSH 无代理流式分发（目标机甚至无需预装 `ibench` 或 `rsync`），可配置**机房多卡 Linux 服务器**与**开启了 `Docker容器` 选项的云算力容器实例**（支持 `/root/data` 只读共享存储卷挂载）。
  - **多卡自动排他调度**：基于操作系统内核级 `flock` 自动在多卡池（`device_ids = [0..7]`）中抢占空闲卡并注入可见性环境变量，协调共享同一 work_root 的进程。
- **`Harbor-Infra` 任务目录规范与静态检查**
  - 每个任务都是自包含目录（`task.toml` + `instruction.md` + `workspace/` + `baseline/` + `eval/` + `solution/`）。
  - **公开反馈与终评分包**：Agent 可调用 `ibench-dev-eval --mode test|bench|profile` 获取公开用例的编译报错、数值误差与延迟反馈；隐藏测试集 `eval/verify.py` 在盘中**物理不存在于工作区与远程执行包中**，仅在 Agent 退出后由单独的 Verifier 执行并产出权威 `verifier/reward.json`。
  - 外部 CLI 与 process 模式适用于可信环境，未提供强安全隔离。内置**可编辑文件白名单校验**、**符号链接逃逸拦截**与 **Python AST 禁用调用扫描**。
- **Agent 完全解耦 + 标准 ATIF 轨迹记录**
  - 开箱支持挂载**外部自主 CLI Coding Agent**（Claude Code、Codex CLI、OpenHands 或自研 RSI 脚本）以及**内置 OpenAI 兼容 API 多轮自进化循环**（自动保存最高公开加速比快照，防止后续轮次负优化回退）。
  - 每次运行自动产出兼容 Harbor 的 **ATIF `trajectory.json`**、盘中加速比进化曲线 **`dev_eval_history.jsonl`**、**`job_summary.json`** 与 Markdown 评测报告 **`report.md`**。

---

## 快速开始（零外部依赖，开箱即跑）

控制端仅依赖 **Python >= 3.11 标准库**，克隆仓库后无需安装任何重型依赖即可直接运行（也可通过 `uv pip install -e .` 安装全局 `ibench` 命令）：

### 1. 查看已注册硬件插件与配置的节点
```bash
PYTHONPATH=src python3 -m ibench targets --config configs/targets.local.toml
```

### 2. 节点连通性与硬件环境体检（`doctor`）
探测本机 CPU 沙箱与本机 NVIDIA GPU（如 RTX 4060 Laptop）硬件信息：
```bash
PYTHONPATH=src python3 -m ibench doctor --config configs/targets.local.toml
```

### 3. 查看内置样板题库（含 CPU 自检和 CUDA 任务）
```bash
PYTHONPATH=src python3 -m ibench tasks list
```

### 4. 运行 Harbor 风格的题目完整性自检（`tasks check`）
自动使用与目标兼容的每道题的 `solution/`（Oracle 参考优化解）在目标节点上执行完整评测并验证通过率与加速比：
```bash
PYTHONPATH=src python3 -m ibench tasks check --target local_cpu
```

### 5. 评测外部 CLI Agent 或内置大模型 RSI 循环

- **方式 A：评测外部自主 CLI Agent（如 Claude Code / Codex / 自定义脚本）**
  框架会在隔离工作区的 `PATH` 中自动注入 `ibench-dev-eval` 工具，并传入 `$IBENCH_INSTRUCTION_FILE` 与 `$IBENCH_HARDWARE_FILE`：
  ```bash
  PYTHONPATH=src python3 -m ibench run \
    --config configs/targets.local.toml \
    --targets local_cpu \
    --tasks "kernel/*" \
    --agent external \
    --agent-name my-cli-agent \
    --agent-cmd 'claude -p "阅读 INSTRUCTION.md 和 HARDWARE_CONTEXT.json，优化代码并用 ibench-dev-eval --mode bench 验证加速比"'
  ```

- **方式 B：运行内置 OpenAI 兼容多轮自进化（RSI）Agent**
  ```bash
  export OPENAI_API_KEY="sk-..."
  export OPENAI_BASE_URL="https://api.openai.com/v1"

  PYTHONPATH=src python3 -m ibench run \
    --config configs/targets.local.toml \
    --targets local_nv_4060 \
    --tasks "kernel/*,kv_cache/*,joint/*" \
    --agent llm-rsi \
    --model gpt-4o \
    --max-turns 5
  ```

---

## 仓库目录结构

```text
RSI_muti_infra/
├── pyproject.toml
├── configs/
│   ├── targets.local.toml           # 本机开箱即用配置（local_cpu + local_nv_4060）
│   └── targets.example.toml         # 完整生产配置模板（本地服务器 Docker、内网多卡 SSH、云实例、沐曦、昇腾）
├── docs/
│   ├── architecture_spec.md         # 主流 Benchmark（Harbor/KernelBot/SWE-ReX 等）调研与总体架构规范
│   ├── task_authoring_guide.md      # 新建 Kernel / KV Cache / 联合优化题目的规范指南
│   └── hardware_and_targets_guide.md# 本地 Linux 服务器、云平台 Docker 实例及异构硬件（NV/沐曦/昇腾）接入指南
├── src/ibench/
│   ├── cli.py                       # `ibench` 命令行主入口
│   ├── core/                        # Layer 1 微型核心引擎（数据契约、任务加载、防作弊、双阶段评测、编排器、ATIF 轨迹）
│   ├── runtime/                     # 2x2 正交运行时（Local/SSH x Process/Docker）与内核级 flock 多卡锁
│   ├── plugins/hardware/            # Layer 2 薄层硬件插件（cpu_mock, nvidia, metax, ascend）
│   ├── agents/                      # 被测 Agent 适配器（Oracle, NoOp, ExternalCLIAgent, OpenAICompatRSIAgent）
│   └── kits/                        # Layer 3 面向出题人的跨硬件计时（CUDA/MACA/CANN Event + L2 冲刷）与数值校验工具包
├── benchmarks/                      # 内置GPU 评测及 CPU 自检任务
│   ├── kernel/rmsnorm_residual_fused/
│   ├── kv_cache/paged_kv_int8_quant/
│   ├── joint/cuda_gqa_decode/
│   └── joint/mini_decode_pipeline/
└── tests/
    └── test_framework.py            # 自动化单元与端到端集成测试
```

---

## 评测产物目录规范（`runs/<job_id>/`）

每次运行自动生成如下标准化产物，既方便人工复盘排行榜，也可用于自进化轨迹分析：

```text
runs/<job_id>/
├── job_summary.json                 # 全局指标：CompileRate, PassRate, Fast@1.0x/1.2x/1.5x, GeoMeanSpeedup
├── report.md                        # 可直接阅读的 Markdown 汇总成绩单与 RSI 轮次进化曲线
├── config.json                      # Job 配置摘要
├── result.json                      # 按 Task × Target × Agent × Model 汇总
└── trials/<task>__<target>__<agent>[__<model_key>]__t0/
    ├── config.json                  # 本次预算与任务哈希
    ├── result.json                  # 状态、用量与计时
    ├── candidates/                  # 公开评测候选快照
    ├── hardware_context.json        # 目标节点实时探测到的硬件型号、驱动/SDK 与架构快照
    ├── dev_eval_history.jsonl       # Agent 在盘中每一轮调用 dev-eval 的精度、耗时与加速比轨迹
    ├── agent/
    │   └── trajectory.json          # ATIF-v1.8 交互轨迹，按 CLI 可用事件记录
    ├── submission/                  # Agent 最终提交的代码快照
    └── verifier/
        ├── verify_stdout.log        # 终评运行日志（含绑定的加速卡号与退出码）
        └── reward.json              # 隐藏测试集终评权威得分
```

---

## 进阶文档索引

1. [主流 Benchmark 调研与总体架构设计规范](docs/architecture_spec.md)
2. [任务开发指南：如何新增 Kernel / KV Cache / 联合优化任务](docs/task_authoring_guide.md)
3. [硬件节点与异构平台接入指南（本地 Linux 服务器 / 云容器 / NV / 沐曦 / 昇腾）](docs/hardware_and_targets_guide.md)
