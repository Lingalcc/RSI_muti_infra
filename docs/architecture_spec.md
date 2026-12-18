# 主流 Agent / Infra Benchmark 调研与 `RSI_muti_infra` 框架设计方案

> [!IMPORTANT]
> **核心思路转变（Framework-First，渐进演进）**：参考 Terminal-Bench 的底层框架 **Harbor**，优秀的评测框架**不在核心引擎里写死具体业务类型（Kernel / KV / 引擎优化）或各家硬件编译细节**，而是先锚定一套**稳定的任务目录协议（Task Spec）、远程/本地沙箱执行桥（Runtime）、双阶段验证契约（Dev Feedback + Isolated Verifier）与 Agent 轨迹标准（ATIF）**。框架底座定型后，具体的沐曦/昇腾硬件适配与 L1/L2/L3 题库均可作为独立模块按需、渐进填充，无需重构核心框架。

---

## 1. 主流 Benchmark 深度调研：它们如何设计 `Task` 与 `Bench`？

我们重点拆解了当前业界最具代表性的 **6 个 Agent 与高性能/Infra 评测系统**，提炼其在 **Task 组织** 与 **Harness 架构** 上的核心设计模式与局限：

### 1.1 六大代表性基准架构拆解

| Benchmark / 框架 | 核心定位 | `Task` 是如何设计的？ | `Bench (Harness)` 是如何设计的？ | 对我们的启发与直接套用的痛点 |
| :--- | :--- | :--- | :--- | :--- |
| **Terminal-Bench 2.0 & `Harbor`** (`laude-institute/harbor`) | 通用终端 Agent 评测事实标准 | **“目录即任务”自包含契约**：`task.toml` + `instruction.md` + `environment/` + `solution/`（官方可跑通的 Oracle 解，用于自检题目）+ `tests/test.sh`（隐藏验证脚本） | **`Job → Trial = Task × BaseAgent × BaseEnvironment × Verifier`**：Agent 跑完后才把 `tests/` 注入环境执行，写出结构化 `/logs/verifier/reward.json`；全程产出标准 **ATIF (`trajectory.json`)** 轨迹 | **启发**：任务目录契约、Oracle 自检、`BaseAgent` 解耦、`reward.json` 与 ATIF 极其优雅。<br>**痛点**：默认假设每跑一个 Trial 都动态 `docker build/run` 新容器（**依赖 Docker-in-Docker**），且只有**事后一次性评分**，缺少硬件优化必需的“盘中编译/测速反馈”与单卡排他锁 |
| **GPU MODE (`KernelBot` + `popcorn-cli`)** | 社区与 Agent GPU Kernel 竞赛平台 | `task.yml` + `reference.py`（输入生成与金标准）+ `submission.py` 模板；测试集按种子与 Shape 拆分为公开测试、公开测速网格与隐藏榜单集 | **端云分离（Client-Worker）**：Agent 在本地改代码，通过 `popcorn-cli` 提交四种模式：`test`（编译+正确性）、`benchmark`（测速）、`profile`（调用 `ncu` 拿硬件计数器）、`leaderboard`（隐藏集终评） | **启发**：四级命令（`test/bench/profile/submit`）完美契合 RSI 多轮优化，且 **GPU 节点只在测速的几秒钟被单卡加锁占用**，极其省卡钱！<br>**痛点**：仅限单文件算子，不支持多文件仓库级（如 KV 子系统 / vLLM 联合优化）任务 |
| **SWE-Perf & `SWE-ReX`** (`SWE-agent`) | 真实代码库级性能优化 & 远程沙箱运行时 | 真实仓库快照 + 性能目标说明；采用**双门禁评估**：① 原有功能单测必须全过；② 同机运行 Warmup + 多轮统计（中位数/去极值均值）对比基线提交计算加速比 | **`SWE-ReX` 远程运行时桥**：不在目标容器里套娃起 Docker，而是在远程容器内驻留一个极轻量的 HTTP/SSH Runtime Agent，让控制端用同一套 Python 接口操控本地或任意云端容器 | **启发**：**无须 Docker-in-Docker** 即可接入云端已开启的容器实例；且坚持**同机实时校准 Baseline**，避免跨机器或机器负载波动导致加速比失真 |
| **MLE-bench** (OpenAI) | 长周期机器学习工程 Agent 评测 | 竞赛级多文件任务，严格区分公开开发数据与 `/private` 隐藏测试集 | **盘中校验服务 + 权限隔离**：在环境内给 Agent 提供受限的 `validate_submission` 工具做盘中格式/开发集自检，同时以操作系统权限/物理隔离保护 `/private` 终评脚本不被 Agent 偷看 | **启发**：解决了“既要让 Agent 多轮自进化拿到反馈，又要绝对防止 Agent 针对隐藏测试集作弊/过拟合”的核心矛盾 |
| **MultiKernelBench & PyTorch `BackendBench`** | 跨硬件（NV/昇腾/MUSA等）算子评测 | 统一 Reference 算子定义 + 覆盖边缘 Stride/未对齐 Shape 与真实大模型 Shape 的测试矩阵 | **薄层硬件后端注册（`@register_backend`）** + **Anti-Hack 防作弊检测**（拦截暗中回退调用 `torch.matmul` / `F.*` 原生算子或异步流不等待等伪加速手段） | **启发**：跨硬件差异应当收敛在目标节点的薄层插件内，且必须具备静态+动态防作弊（Anti-Reward-Hacking）校验 |
| **Inspect AI** (UK AISI) | 模块化大模型/Agent 评测框架 | `Task = Dataset + Solver + Sandbox + Scorer` 四元组声明式组合 | 将**评分器（Scorer）**与**执行沙箱（Sandbox）**彻底分离，方便同一任务在不同沙箱后端（Local / SSH / K8s）间切换 | **启发**：跨硬件横向对比（同一 Task 投递到 NV / 沐曦 / 昇腾三个 Target）天然适合 `Task × Target` 笛卡尔积调度模型 |

---

## 2. 结合你的两类目标环境（本地 Linux 服务器 + 云算力平台）的架构映射

框架必须同时覆盖**本地物理/虚拟 Linux 服务器（本机直跑或内网 SSH）**与**你截图中的云算力平台实例（支持开启 `Docker容器` 选项）**。我们将“连接位置”与“沙箱隔离方式”解耦为 **`2 × 2` 正交执行矩阵**，融合 **Harbor 的容器隔离能力** 与 **GPU MODE 的按需单卡评测体验**：

| 真实运行场景与平台特征 | 传统单一模式 Benchmark 的局限 | 我们的框架针对性设计（`Transport × Sandbox` 正交解耦） |
| :--- | :--- | :--- |
| **1. 本地 Linux 物理服务器 & 本机测评（不一定用云）** | 很多云原生框架强依赖特定云厂商 API（如 Modal/Daytona），无法在实验室/机房内网的离线本地 Linux 服务器上直接跑 | **本地测评是一等公民（`LocalTransport` + `SSHTransport`）**：<br>① **单机一体模式**：直接在装有 NV/沐曦/昇腾卡的本地 Linux 服务器（或当前 4060 开发机）上运行，无需任何云端或 SSH 配置；<br>② **内网多机模式**：开发机通过局域网 SSH 连接机房内的多台异构本地 Linux 服务器统一调度 |
| **2. 云平台支持开启 `Docker容器` 开关（以及装有 Docker 的本地 Linux 服务器）** | 若只支持宿主机裸进程，Agent 执行任意命令可能污染环境；若强制要求 Docker，遇到无 root/Docker 权限的共享服务器又跑不起来 | **`DockerSandbox` 与 `ProcessSandbox` 双沙箱自由切换**：<br>① **`docker` 模式（Harbor 级强隔离）**：在本地 Linux 服务器或开启了 `Docker容器` 的云实例上，每轮评测拉起独立容器并透传指定加速卡（`--gpus` / 昇腾 `ascend-docker-runtime` / 沐曦设备挂载），环境 100% 干净可复现；<br>② **`process` 模式（轻量免 Docker）**：在未开 DinD 或无 Docker 权限的机器上，直接基于 Conda/Venv + `/tmp` 独立进程组隔离运行 |
| **3. 云端 GPU 按量计费昂贵（如 A100 `¥9.64/卡/小时`），或本地服务器多卡需多人共享** | 若让 Agent 全程独占整台机器或整张卡，思考和改代码的 90% 时间里加速卡都在空转 | **控制面与硬件执行面可分可合 + 单卡 `flock` 队列**：Agent 既可跑在本机/便宜 CPU 节点，仅在调用 `dev-eval` 与 `verify` 的几秒钟占用目标卡；同一台 8 卡本地 Linux 服务器可按卡号自动加锁并发跑 8 个评测任务互不干扰 |
| **4. 云实例系统盘 `30 GB` + `共享存储卷 (/root/data 只读)`，本地服务器有大盘目录** | 大模型权重、推理引擎源码、KV Trace 动辄几十 GB，频繁打包传输或复制会撑爆小系统盘 | **三层存储约定**：<br>① **镜像/基础环境层**固化厂商 SDK（CUDA / MACA / CANN）；<br>② **只读共享数据层**（云端 `/root/data` 或本地服务器 `/data/shared` 只读挂载进容器）存放模型权重与大型基线仓库；<br>③ **临时评测层**仅传输百 KB 级候选代码增量或创建 `git worktree`，测完即焚 |
| **5. 多厂商软件栈并存（NV / 沐曦 MACA / 昇腾 CANN）** | 若在控制端强行安装所有厂商 PyTorch 依赖，必然包冲突 | **控制端零硬件依赖**：控制端仅含纯 Python 调度逻辑；厂商环境完全隔离在各自的本地服务器或各自的 Docker 镜像内 |

---

## 3. “先定框架、细节渐进”的三层解耦架构设计

遵循你提出的 **“先定好一个开发框架，具体细节（各个硬件适配等）慢慢来，不用一次做完”**，我们将系统严格切分为**稳定不变的核心底座（Layer 1）**与**后续渐进扩充的插件/套件（Layer 2 & Layer 3）**：

```mermaid
flowchart TB
    subgraph L1["Layer 1: 稳定微型核心框架 (Core Harness —— 第一阶段一次性定型)"]
        CLI["统一 CLI 与编排器 (ibench run / check / doctor)"]
        TaskLoader["Harbor-Infra 任务加载器 (解析 task.toml 与目录契约)"]
        AgentHub["Agent 适配层 (BaseAgent: 外部 CLI Agent / 内置 LLM 多轮驱动)"]
        EvalBridge["双阶段评测桥 (盘中 dev-eval 反馈 vs 盘后隔离 Verifier)"]
        RuntimeAbs["正交运行时与沙箱层 (Local/SSH × Docker/Process + 单卡 flock 队列)"]
        Logger["ATIF 标准轨迹 + RSI 多轮性能进化曲线 + reward.json 汇总"]
    end

    subgraph L2["Layer 2: 渐进式硬件插件层 (Hardware Target Plugins —— 用到哪个接哪个)"]
        P_CPU["cpu_mock 插件 (框架自测与无卡联调 —— 首发内置)"]
        P_NV["nvidia 插件 (本机 4060 & 云端 A100/A800 —— 首发内置)"]
        P_MX["metax 沐曦插件 (MACA / mcTriton —— 后续按需接入)"]
        P_ASC["ascend 昇腾插件 (CANN / AscendC / Triton-Ascend —— 后续按需接入)"]
    end

    subgraph L3["Layer 3: 面向出题人的评测辅助包与题库 (Eval Kits & Tasks —— 持续沉淀)"]
        Kit1["kernel_kit (算子对齐、Warmup、L2 冲刷、Event 计时辅助函数)"]
        Kit2["kv_kit (有状态序列回放、显存水位、精度/余弦相似度门禁辅助)"]
        Kit3["joint_kit (端到端吞吐/TTFT/TPOT 与 Git Worktree 补丁压测辅助)"]
    end

    CLI --> TaskLoader
    CLI --> AgentHub
    AgentHub <--> EvalBridge
    EvalBridge --> RuntimeAbs
    RuntimeAbs --> P_CPU
    RuntimeAbs --> P_NV
    RuntimeAbs -.->|"后续扩展无需改 Layer 1"| P_MX
    RuntimeAbs -.->|"后续扩展无需改 Layer 1"| P_ASC
    EvalBridge --> Logger
    TaskLoader --> L3
```

### 为什么这个分层能保证“框架先定好，后面慢慢填细节不返工”？
1. **核心引擎对具体业务“零感知”**：就像 `Harbor` 核心并不知道题目是在修 Bug 还是在配 Nginx 一样，我们的 **Layer 1 核心引擎**只认标准入口脚本和标准输出 `reward.json` / `feedback.json`。无论未来题目是写单算子 CUDA、写 Paged KV 量化、还是改 vLLM 调度器，**Layer 1 一行代码都不用改**。
2. **硬件适配与核心调度“弱耦合”**：新增一种国产卡（比如沐曦或昇腾，甚至未来的寒武纪/摩尔线程），不需要改调度器、不需要改 Agent 接口，只需要：
   - 在云平台开一个带厂商预置镜像的容器实例，配进 `targets.toml`；
   - 在 `plugins/hardware/` 下加一个百行以内的薄插件（告诉框架：该平台叫什么、绑卡环境变量是 `MACA_VISIBLE_DEVICES` 还是 `ASCEND_RT_VISIBLE_DEVICES`、如何探测卡型号与同步设备流）。

---

## 4. 标准设计规范一：`Harbor-Infra` 任务目录规范（Task Spec v1）

深度借鉴 `Harbor` 的 `task.toml + instruction.md + solution/ + tests/` 结构，并融合 `GPU MODE` 与 `MLE-bench` 的**“公开盘中反馈 + 隐藏终评隔离”**设计，所有类型的题目（Kernel / KV / 联合优化）统一采用以下自包含目录结构：

```text
benchmarks/<suite_name>/<task_id>/
├── task.toml                # 任务元数据、超时预算、支持平台标签、共享卷需求
├── instruction.md           # 给被测 Agent 阅读的完整任务说明、优化目标与允许修改的范围
├── workspace/               # 【Agent 可见 & 可编辑】初始代码工作区（Starter Code）
│   └── ...                  # 单文件 solution.py 或多文件子工程均可
├── baseline/                # 【只读，运行在硬件节点】同机实时校准的基线实现（消除机器差异）
│   └── ...
├── eval/                    # 【只存在于控制端/硬件端隔离区，Agent 绝对不可读！】
│   ├── dev_eval.py          # 盘中反馈入口：供 Agent 迭代调用（支持 compile / test / bench / profile）
│   └── verify.py            # 终评 Verifier：包含隐藏 Shape/随机种子与防作弊检查，产出 reward.json
└── solution/                # 【可选但强烈推荐，Harbor 最佳实践】Oracle 参考优化解
    └── ...                  # 运行 `ibench tasks check` 时自动用它验证题目与环境本身无 Bug
```

### 4.1 `task.toml` 声明式配置示例

```toml
schema_version = "1.0"

[task]
id = "kernel/rmsnorm_residual_fused"
category = "kernel"                    # "kernel" | "kv_cache" | "joint" | 自定义标签
difficulty = "medium"
supported_platforms = ["nvidia", "metax", "ascend"]

[workspace]
editable_globs = ["solution.py", "kernels/**/*"]  # Agent 允许修改的白名单，防止篡改接口契约

[agent_budget]
timeout_sec = 900.0                    # 单次 Trial Agent 总时间上限
max_dev_evals = 15                     # 允许 Agent 盘中调用远程硬件编译/测速的最大次数（控成本 & 测样本效率）

[verifier]
timeout_sec = 180.0
repeat_runs = 3                        # 终评重复采样次数，取中位数抑制硬件抖动

[environment]
requires_accelerator = true
min_vram_mb = 4096
shared_readonly_mounts = []            # L2/L3 任务可声明依赖如 ["/root/data/models/Qwen2.5-7B"]
```

### 4.2 盘中反馈命令与终评 `reward.json` 标准契约

1. **Agent 在迭代过程中的唯一硬件交互工具**（自动注入到 Agent 工作区 PATH 中，体验类似 `popcorn-cli`）：
   ```bash
   ibench dev-eval --mode test      # 快速编译 + 公开小用例数值校验
   ibench dev-eval --mode bench     # 公开负载测速，返回相对同机 Baseline 的加速比与显存占用
   ibench dev-eval --mode profile   # 返回算子耗时占比、带宽利用率或硬件 Profiler 关键提示
   ```
   > 每次调用消耗 1 次 `max_dev_evals` 配额，由控制端将 `workspace/` 打包发往目标硬件节点执行 `eval/dev_eval.py` 并返回 JSON，**Agent 全程接触不到 `eval/verify.py` 中的隐藏测试集，也无需一直占着 GPU 卡**。

2. **Trial 结束后的隔离终评输出 (`verifier/reward.json`，兼容并扩展 Harbor)**：
   ```json
   {
     "passed": true,
     "reward": 2.45,
     "stages": {
       "anti_hack_passed": true,
       "compile_passed": true,
       "correctness_passed": true,
       "constraints_passed": true
     },
     "metrics": {
       "baseline_latency_ms": 0.416,
       "candidate_latency_ms": 0.170,
       "speedup": 2.45,
       "peak_memory_mb": 64.2,
       "quality_score": 0.99999,
       "hardware_utilization_pct": 81.5
     },
     "diagnostics": []
   }
   ```

---

## 5. 标准设计规范二：核心框架四大抽象接口

为了保持框架极简、高内聚、易扩展，Layer 1 核心代码仅围绕 **4 个核心抽象类** 构建：

### 5.1 `TargetRuntime`（统一覆盖本地 Linux 服务器与云平台实例，支持 Docker / Process 双沙箱）
```python
class TargetRuntime(ABC):
    """管理目标硬件节点（本机直连 Local 或内网/云端 SSH）上的隔离运行会话（支持 Docker 容器与裸进程两种沙箱）。"""

    @abstractmethod
    def probe_info(self) -> dict[str, Any]:
        """探测节点硬件型号、驱动/SDK 版本、可用卡号及 /root/data 共享卷状态。"""

    @abstractmethod
    def run_isolated_eval(
        self,
        trial_id: str,
        bundle_dir: Path,          # 包含候选 workspace + baseline + 对应的 eval 脚本
        entrypoint_cmd: list[str],
        need_device_lock: bool,    # True 时通过 flock 锁定空闲加速卡并注入 VISIBLE_DEVICES
        timeout_sec: float,
    ) -> EvalExecResult:
        """同步目录 -> 加载镜像环境初始化脚本 -> (可选单卡加锁) -> 独立进程组执行 -> 回收结果并清理临时目录。"""
```

### 5.2 `HardwarePlugin`（薄层异构硬件插件，按需渐进扩展）
```python
class HardwarePlugin(ABC):
    """每种硬件平台仅需实现一个极薄插件，无需耦合具体任务逻辑。"""
    platform_name: str             # "nvidia" | "metax" | "ascend" | "cpu_mock"
    device_visibility_env: str     # "CUDA_VISIBLE_DEVICES" | "MACA_VISIBLE_DEVICES" | "ASCEND_RT_VISIBLE_DEVICES"

    @abstractmethod
    def detect_hardware_context(self) -> dict[str, Any]:
        """在目标节点运行，生成提供给 Agent 阅读的 HARDWARE_CONTEXT.json（卡型号、显存、架构参数、可用编译器）。"""

    @abstractmethod
    def get_sdk_device_helper(self) -> Any:
        """为 eval_kits 提供统一的 synchronize()、flush_l2()、event_timer()、peak_memory() 底层原语。"""
```

### 5.3 `BaseAgent`（对齐 Harbor，无缝接入外部 CLI Agent 与内置模型循环）
```python
class BaseAgent(ABC):
    """被测 Agent 统一适配器接口。"""

    @abstractmethod
    def run_trial(
        self,
        instruction: str,
        hardware_context: dict[str, Any],
        agent_workspace: Path,
        dev_eval_cli_path: Path,   # 指向绑定了当前 Trial 会话的 `ibench dev-eval` 命令
        logs_dir: Path,            # 产出 ATIF 格式 trajectory.json
    ) -> None:
        """在受限工作区内执行多轮探索与代码修改，完成后退出并交由 Verifier 终评。"""
```
- **开箱支持两种适配器**：
  1. `ExternalCommandAgent`：通过命令模板一键挂载 **Claude Code / Codex CLI / OpenHands / 你自己的 RSI Agent 脚本** 进入 `agent_workspace` 自主调用 `ibench dev-eval` 迭代；
  2. `LiteLLMRSIAgent`：内置轻量多轮 API 循环（生成代码 → 自动调 `dev-eval` → 根据报错或性能瓶颈反思改进 → 记录每一轮加速比进化曲线）。

### 5.4 `Job` & `Trial` 结果产物目录（对标 Harbor 输出结构）
每次运行 `ibench run --tasks kernel/* --target cloud_a100 --agent claude-code` 均产出标准结构，方便后续做可视化排行榜或 RL 训练数据回流：
```text
runs/<job_id>/
├── job_summary.json               # 汇总 CompileRate, PassRate, Fast_p, GeoMeanSpeedup, RSI 轮次增益曲线
└── trials/<task_id>__<target_id>__<trial_idx>/
    ├── hardware_context.json      # 当次运行的真实硬件快照（如 RTX 4060 Laptop vs A100-80G）
    ├── dev_eval_history.jsonl     # 盘中每一次迭代评测的耗时与误差变化（核心 RSI 进化指标！）
    ├── agent/
    │   └── trajectory.json        # Harbor ATIF 兼容的完整 Agent 交互轨迹
    ├── submission/                # Agent 最终提交的代码快照与 git diff
    └── verifier/
        ├── verify_stdout.log
        └── reward.json            # 隐藏集终评权威得分
```

---

## 6. 渐进式落地路线（从小而稳的框架底座开始）

按照“**先立框架，细节慢慢推进**”的节奏，建议我们将开发拆为松耦合的四步，**当前第一步只聚焦把核心框架（Layer 1）与本机/云端通用通路打磨扎实**：

1. **Milestone 1：核心框架骨架与协议定型（当前立即实施）**
   - 搭建完整的 `Layer 1 Core Harness`：
     - `Task` 规范解析器与题目自检工具（`ibench tasks list / check`）
     - 节点配置（`targets.toml`）与无 DinD 运行时（`LocalTarget` 支持本机 RTX 4060 + `SSHDevBoxTarget` 支持你截图中的云端容器实例，含节点连通性体检命令 `ibench doctor` 和单卡 `flock` 锁）
     - 盘中 `ibench dev-eval` 反馈桥 + 盘后隔离 `Verifier`（含基础文件白名单与静态 Anti-Hack 校验）
     - `BaseAgent` 抽象（内置 `ExternalCommandAgent` + `LiteLLMRSIAgent` 骨架）与 `runs/` 标准轨迹及 `reward.json` 汇总器
   - 内置 `cpu_mock` 与 `nvidia` 两个首发薄层硬件插件，配 **1 个端到端样板任务**（含 `baseline/`、`workspace/`、`eval/`、`solution/`），在本机直接跑通 `doctor → tasks check → trial run → report` 全流程。
2. **Milestone 2：沉淀三类评测辅助工具包（`ibench_kits`）与代表性样板题**
   - 在不改动核心框架的前提下，逐步编写 `kernel_kit`、`kv_kit`、`joint_kit` 辅助库，分别做出 Kernel 优化、KV Cache 优化、联合优化的标准题目模板。
3. **Milestone 3：接入云平台容器实例与沐曦 / 昇腾硬件插件**
   - 当你在云平台开好 NV / 沐曦 / 昇腾容器实例（并挂载好 `/root/data` 共享卷）后，用 `ibench doctor` 验证 SSH 连通性，逐个补齐 `metax` 与 `ascend` 的薄层 `HardwarePlugin` 和厂商 Profiler 提示提取器。
4. **Milestone 4：批量题库扩充与多硬件 Agent 横评看板**
   - 批量导入/编写题目（或编写从 `MultiKernelBench` / `KernelBench` 自动转换为我们 `Task Spec` 目录格式的转换脚本！），开展不同 Agent 在异构硬件上的 RSI 能力横评。

---

## 7. 请确认这套框架方案

这套结合了 **Harbor 目录与解耦架构 + GPU MODE 盘中远程单卡评测体验 + 无 DinD 云容器实例适配** 的方案，是否契合你“先定好开发框架，硬件与任务细节后续渐进推进”的想法？

如果认可该框架结构：
- 你可以直接点击 **Proceed**（或告知任何想微调的命名/目录习惯，例如 CLI 命令名用 `ibench` 还是 `rsibench`）；
- 我将首先为你高质量落地 **Milestone 1（完整核心开发框架骨架 + 本地/SSH 云容器运行时 + 本机 4060 / Mock 双环境闭环验证）**，为你后续渐进添加任务和接入云端异构容器打下干净、稳固的底座。
