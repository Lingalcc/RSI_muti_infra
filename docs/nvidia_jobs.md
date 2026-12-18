# NVIDIA 横评与轨迹采集

## 一次 Job 测什么

用同一个起始工作区、公开反馈接口和终评规则，分别在 RTX 4090、A100、A800 上运行各 Agent。每个 Trial 都创建独立进程和临时工作区，框架不传递先前的提交和轨迹。当前串行调度。重复次数控制独立搜索次数，题目中的 `repeat_runs` 控制一次终评的重复计时次数。

| 任务 | 输入与测量边界 | 指标 |
| --- | --- | --- |
| `kernel/rmsnorm_residual_fused` | CUDA FP16，残差相加与 RMSNorm，终评含非对齐形状 | 校验两个输出，计时整个融合函数 |
| `joint/cuda_gqa_decode` | CUDA FP16，预分配 KV，一次写入和单步 GQA 解码 | 校验输出和缓存，计时完整 step |

两个任务均为 600 秒、12 次公开评测、3 次终评重复计时。开发阶段的 test、bench、profile 每次均计一次，profile 可返回任务定义的提示。每个任务用固定用例，同卡测量原始 baseline 与候选实现。这里只测两个局部工作负载，没有测量完整推理服务。CPU 模拟的 KV 量化和 mini decode 只参与自检。

## 快速上手

在仓库根目录运行。控制端使用 Python 3.11+，下列两条命令无需登录 Agent 或远程服务器。

```bash
export PYTHONPATH="$PWD/src"
python3 -m ibench run -f configs/jobs/nvidia.toml --plan
python3 -m ibench run -f configs/jobs/smoke.toml
```

[默认 Job](../configs/jobs/nvidia.toml) 包含 36 个 Trial。第一次实测可以把 n_attempts 改为 1 并只选一个目标。每次执行会创建新 Job，复用已有 job-id 会被拒绝。Job 内的相对路径从 TOML 所在目录计算，命令行路径从当前目录计算。

### 配置节点

把 [NVIDIA 模板](../configs/targets.nvidia.toml) 复制到 Git 忽略的 `configs/targets.toml`。把 ssh_host 改为可免交互登录的地址或 SSH 别名，非 22 端口要设 ssh_port。每台机器指定对应 python_bin 和 device_ids。建议每个目标固定一张空闲卡，统一 PyTorch、CUDA 和 Triton 版本。工作节点需要 bash、tar、python3 和支持 CUDA 的 PyTorch 环境。编译 Triton 时还需相应的 C 编译器与 Python 开发头文件。若使用本机节点，改用 transport = "local"。

```bash
cp -n configs/targets.nvidia.toml configs/targets.toml
# 填写实际节点后，先检查环境，再运行参考解
python3 -m ibench doctor --config configs/targets.toml
for gpu in rtx4090 a100 a800; do
  python3 -m ibench tasks check --config configs/targets.toml --target "$gpu" || break
done
```

探测阶段和每次运行均检查分配到的 NVIDIA 设备。CUDA 不可用、误连其他型号、显存不够会阻止正常计分。Docker 运行时也在分配设备后探测。文件锁只在共享同一 work_root 的协作进程间生效。

### 配置 Agent

控制端需安装并登录所选的 CLI。样例中的 `model = ""` 使用 CLI 本地默认模型，正式比较建议填入确切的 model 和 version，保留配置与软件版本。可重复添加不同名字的 `[[agents]]`，也可以启用示例中注释的 llm-rsi，通过 OPENAI_API_KEY 和 OPENAI_BASE_URL 配置。不要在命令或配置里写密钥。

```bash
python3 -m ibench run -f configs/jobs/nvidia.toml --config configs/targets.toml --plan
# 下面这条命令会实际启动 Agent，产生模型费用和 GPU 使用量
python3 -m ibench run -f configs/jobs/nvidia.toml --config configs/targets.toml
```

Agent 在控制端编辑代码，通过 `ibench-dev-eval --mode bench` 请求控制端分发候选。若 CLI 重置 PATH，可用 `./.ibench_requests/ibench-dev-eval`。不需要给 Agent 开放 SSH 工具。对于自定义 CLI，支持 format 为 text、codex 或 claude。普通文本只能记录输出和框架观察到的评测。结构化流需要有结束事件。CLI 事件结构可能随版本变化，先检查一次实际运行的输出和未解析事件数。

## 产物与分析

借鉴 [Harbor 的任务布局](https://docs.harborframework.com/tasks/overview) 与 [ATIF 规范](https://docs.harborframework.com/agents/atif)。轨迹文件采用 ATIF-v1.8。Job TOML、task.toml、评分字段和 trials 子目录保留 ibench 的扩展，需用 ibench 命令运行。

```text
runs/<job>/
  config.json                  计划、命令与配置摘要
  result.json                  by_target_agent 分组统计和全部 Trial
  job_summary.json             兼容旧入口
  report.md                    汇总和逐次链接
  trials/<task>__<target>__<agent>__t0/
    config.json                任务哈希、Agent、预算和重复序号
    hardware_context.json      节点探测记录
    agent/
      trajectory.json          ATIF 步骤、工具调用、观察及用量
      stdout.log               外部 CLI 输出，结构化模式下只保存解析过的事件
      stderr.log               外部 CLI 诊断
    candidates/0001/           通过静态检查后送测的工作区
    dev_eval_history.jsonl     含失败的公开评测记录与候选哈希
    submission/                最终工作区
    verifier/
      reward.json              终评成绩或失败记录
      verify_stdout.log        实际执行终评后产生
    result.json                状态、耗时、用量和成绩
    exception.txt              有错误信息时产生
```

- 以 `dev_eval_history.jsonl` 的 iteration 统计评测次数。CLI 命令和框架反馈可能描述同一次评测，不要按 ATIF 工具调用总数计算 GPU 交互。静态检查拒绝也消耗一次预算，但没有送到设备上。
- 公开摘要存在时写入 `reasoning_content`，用 `extra.reasoning_summary_available` 标记。普通回答中的优化说明保留在 message 中。服务商未提供的私有思维链无法采集。推理 Token 数量也不能还原推理文本。缺失的 Token 和费用按未知处理。
- 通过率、Fast ≥1.2× 以所有已记录的 Trial 为分母，环境错误和 Agent 错误单列。几何平均只含通过且加速比为正的 Trial。出现环境错误时先补齐对应实验再比较。agent_duration_sec 包含公开评测等待，排除终评。duration_sec 包含终评。开发集曲线只展示通过并有测速的记录。
- 命令返回非零表示存在环境、Agent、终评执行或配置错误。候选精度或约束失败属于实验结果，可从 result.json 的 status 查看。
- 开发包排除 verify.py。外部 CLI 仍以控制端用户权限运行，process 模式也没有强隔离。请在专用环境运行可信命令。日志可能包含路径、代码、工具输出和身份信息，归档或发布前检查敏感内容。完整隔离和抗恶意提交尚未验证。
