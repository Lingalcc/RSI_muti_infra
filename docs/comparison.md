# 同一道题在不同硬件上的模型横评

首次使用从 [compare.toml](../configs/jobs/compare.toml) 开始。它固定题目和 Agent，改变模型与硬件。默认每个组合独立运行一次，共 9 次。这里的硬件负责运行候选代码，模型仍由各自的服务商或自建端点提供。

| 模型 | RTX 4090 | A100 | A800 |
| --- | --- | --- | --- |
| DeepSeek | 独立做题 | 独立做题 | 独立做题 |
| Qwen | 独立做题 | 独立做题 | 独立做题 |
| Claude | 独立做题 | 独立做题 | 独立做题 |

## 四个配置入口

| 想改什么 | 去哪里改 |
| --- | --- |
| 任务 | 选择 `job.tasks`。每题自己的 [task.toml](../benchmarks/kernel/rmsnorm_residual_fused/task.toml) 决定支持平台、可编辑文件、时间、反馈次数和终评次数。新增题目见[出题指南](task_authoring_guide.md)。 |
| 硬件 | `job.targets` 选择节点名，节点的 SSH、Python、卡号和预期型号放在 [targets 配置](../configs/targets.nvidia.toml)。同平台不同机器用不同节点名。 |
| 模型 | 在 `[models.ds]` 之类的表中按 Agent 类型填写模型 ID。别名方便筛选，实际传给 CLI 的是右边的 ID。 |
| Agent | 在 `[[agents]]` 中设置唯一名称、类型以及可使用的 `models`。只用一种模型时也可以直接写 `model = "…"`。 |

```text
compare.toml → plan_job → 每个兼容组合的独立 Trial → report.md
                              │
                   控制端启动 Agent，传入模型 ID
                              │
               Agent 读取任务和目标设备信息，编辑代码
                              │
                   可选公开评测 ↔ 目标节点执行
                              │
                 保存提交 → 目标节点隐藏终评
                              ↑
verify --submission ──────────┘
```

每次 Trial 都从初始工作区开始。Job 当前串行运行。硬件、任务或模型映射有缺失时，先修正配置。一个 Job 中所选任务都要支持所有选中的目标。如需比较 CUDA 专用任务与昇腾专用任务，请分开建立 Job。

## 跑一次实验

在仓库根目录使用 Python 3.11 及以上版本。以下命令只读取本地配置，或在本机进行 CPU 自检。

```bash
export PYTHONPATH="$PWD/src"
python3 -m ibench tasks list
python3 -m ibench run -f configs/jobs/compare.toml --plan
python3 -m ibench run -f configs/jobs/compare.toml --agent opencode --model qwen --target a100 --plan
python3 -m ibench run -f configs/jobs/smoke.toml
```

正式实验前，复制节点模板并修改 `ssh_host`、`python_bin`、`device_ids` 和 `expected_gpu`。目标 Python 需能运行相应加速器版本的 PyTorch。节点放在本机时设 `transport = "local"`。多个目标可使用不同的 Python 环境，建议填写绝对路径。

```bash
cp -n configs/targets.nvidia.toml configs/targets.toml
# 编辑 configs/targets.toml 后再运行
python3 -m ibench doctor --config configs/targets.toml
python3 -m ibench tasks check --config configs/targets.toml --target a100 --filter kernel/rmsnorm_residual_fused
```

在控制端安装所选 CLI，配置服务商账号和模型权限。用 `opencode models` 核对模板中的模型 ID，并按账号和地区替换。模型路由表不配置服务商或转换协议。配置文件里不要放密钥。外部命令和提交的代码都应来自可信来源，process 模式及 CLI 工作区不提供强安全隔离。

- [OpenCode](https://opencode.ai/docs/models/) 使用 `provider/model`，框架通过 `opencode run --model … --format json` 调用。
- [Claude Code](https://code.claude.com/docs/en/cli-reference) 使用 `claude --model … -p`，类型为 `claude-code`。
- [Codex](https://developers.openai.com/codex/cli/reference/) 使用 `codex exec --model …`，类型为 `codex`。

下列命令会调用模型并使用 GPU。可以先只跑一个组合，再运行整组。带 `-f` 时，`--task`、`--target`、`--agent`、`--model` 在 Job 内按名称精确筛选，支持逗号分隔。模型列表用别名筛选，直接配置的单个模型用完整 ID 筛选。预览只验证本地配置，无法验证远端账户权限。

```bash
python3 -m ibench run -f configs/jobs/compare.toml --config configs/targets.toml --model ds --target a100
python3 -m ibench run -f configs/jobs/compare.toml --config configs/targets.toml
```

不使用 Job 文件也可以单独跑一题。直接传给 `--model` 的值为 CLI 接受的完整模型 ID。

```bash
python3 -m ibench run --config configs/targets.toml --target a100 \
    --task kernel/rmsnorm_residual_fused --agent claude-code --model claude-sonnet-4-6
```

如果要比较 Agent，取消模板里 Claude Code 的注释，筛选 `--model claude`，即可在同一组硬件上用同一模型分别跑 OpenCode 和 Claude Code。接入其他模型时，需要对应 CLI 的提供商支持该模型和协议。

## 在多台机器独立复评同一份答案

`verify` 只运行提交检查和终评。它先复制一次完整提交，各目标再从该快照分别运行。下面直接使用题目自带的初始代码，也可以换成任一次 Trial 里的 `submission/` 目录。需要包含只读接口文件，不能只传单个优化文件。

```bash
python3 -m ibench verify --task kernel/rmsnorm_residual_fused \
    --submission benchmarks/kernel/rmsnorm_residual_fused/workspace \
    --config configs/targets.toml --targets rtx4090,a100,a800
```

复评记录中的 `submission_hash` 应相同。初次做题和复评使用当前题库，复盘时同时核对每次 Trial 的 `config.json` 中的 `task_hash`。复评有任何未通过会返回非零退出码。

## 如何读结果

先看 `runs/<job>/report.md`，需要分析数据时读取 `result.json` 中的 `by_task_target_agent_model`。每行对应一个任务、目标、Agent 和模型组合。旧字段 `by_target_agent` 会汇合多个模型，仅用于兼容。模型列记录请求的 ID，CLI 如有报告实际解析出的名称，可在 Trial 的 `config.json` 中核对 `agent.model_name`。

- 先看有效次数和总次数。环境故障、Agent 调用失败或超时、终评程序故障会被排除在 `pass_rate_scored` 分母外。代码错误和精度未达标计失败。原始 `pass_rate` 以所有试验为分母。比较时同时报告两种口径，避免遗漏频繁超时的 Agent。
- 再看通过样本的候选延迟中位数与同机基线加速比的几何平均值。跨硬件比较时分别看绝对耗时和相对加速，CPU 自检的数据类型与 GPU 任务有差异。
- `n_attempts` 控制独立做题次数，`repeat_runs` 控制一次终评内的计时重复。正式比较时固定任务版本、模型版本、Agent 版本和预算，增加独立重复次数。单次结果适合检查流程。
- 逐次运行状态在 Trial 的 `result.json`。实际完成的终评原始成绩保存在 `verifier/reward.json`，公开评测中发生的环境错误仍会令该次实验无效。
