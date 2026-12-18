# 10 道跨硬件 Infra 优化题

这组题衡量 Agent 拿到一台目标机器的信息后，能否写出正确代码，并在未见过的负载上超越同机起始实现。全部是本仓库的新任务，保留原有四道题。设计借鉴 [KernelGenBench 的多芯片算子评测](https://arxiv.org/abs/2607.27231) 和 [RSI Bench 的开放优化任务](https://labs.scale.com/blog/rsi-bench)。评分使用同机加速比，不能直接对照这两个基准的榜单。

## 六道单算子题

每题只改 `main.py`，每次尝试有 600 秒、12 次公开评测。允许 PyTorch、手写内核和按设备或形状选择实现。下表最后一列是需要验证的假设。

| 题目 | 正确性与变化因素 | 在不同硬件上观察什么 |
| --- | --- | --- |
| [1. 变长 Masked Softmax](../benchmarks/kernel/masked_softmax/instruction.md) | 长短行、空前缀、非对齐宽度，掩码位置严格为零 | 整行归约何时需要分块，片上存储能容纳多宽的行 |
| [2. Packed SwiGLU](../benchmarks/kernel/swiglu/instruction.md) | 从同一张量拆出门控和上投影，输出 FP16 | 小批次的启动开销与大批次的带宽瓶颈，融合是否划算 |
| [3. 逐 token INT8 量化](../benchmarks/kernel/row_int8/instruction.md) | 零行、异常值、奇数宽度，整数码逐项相等 | 归约与类型转换开销，是否适合保留中间值或二次读入 |
| [4. 部分 RoPE](../benchmarks/kernel/partial_rope/instruction.md) | 乱序位置查表、部分通道旋转、保持尾部 | 跨步读写、向量宽度、查表缓存与重新排布的成本 |
| [5. 小批量 Linear + GELU](../benchmarks/kernel/skinny_linear_gelu/instruction.md) | 从单 token 到较大批量，权重布局转换计时 | 矩阵指令利用率、分块方案、融合 bias 与 GELU 的收益 |
| [6. 分页 KV Gather](../benchmarks/kernel/paged_kv_gather/instruction.md) | 共享物理页、乱序页表和尾部清零 | 间接访存、缓存局部性与按页或按请求并行的差别 |

## 四道开放式优化题

每题允许新增 Python 模块，重写算法、调度、内存布局和内核。只固定输入、输出、正确性和资源约束。每次尝试有 1200 秒、20 次公开评测。测量从输入就绪到完整结果就绪的耗时，包含调度、重排和状态操作。工作负载由合成张量构成，不包含网络服务和模型下载。

| 题目 | 需要解决的系统问题 | 可探索的方案 |
| --- | --- | --- |
| [7. 变长因果预填充](../benchmarks/system/ragged_prefill/instruction.md) | 混合长短 prompt，保持因果性和请求顺序 | 长度分桶、填充与分段、按形状切换注意力后端 |
| [8. Top-2 MoE 执行](../benchmarks/system/moe_top2/instruction.md) | 从未排序路由到加权输出，热点专家与空专家并存 | token 排序、分组矩阵乘、负载平衡和反向重排 |
| [9. 多步有状态解码](../benchmarks/system/multi_step_decode/instruction.md) | 后一步依赖前一步输出，同时验证每步输出及最终 K/V | 缓存预分配、增量更新、长上下文分块和注意力实现 |
| [10. 受限显存下的 LM Head](../benchmarks/system/chunked_lm_head/instruction.md) | 在额外峰值 64 MiB 内计算每个标签的完整词表负对数似然 | 自适应微批、词表分片、流式归约、投影与损失融合 |

## 先做一个小实验

在仓库根目录执行。以下预览不连接远端，也不消耗模型额度。

```bash
export PYTHONPATH="$PWD/src"
# 10 题 × 3 张 NVIDIA 卡 × 3 个模型，共 90 次，默认固定 OpenCode
python3 -m ibench run -f configs/jobs/infra10.toml --plan
# 先缩小到两个任务、两个目标和一个模型
python3 -m ibench run -f configs/jobs/infra10.toml --plan \
  --task kernel/row_int8,system/moe_top2 --target rtx4090,a100 --model ds
# 三种厂商平台的参考实现自检计划，共 30 次
python3 -m ibench run -f configs/jobs/infra10-check.toml --plan
```

真机运行前按[横评指南](comparison.md)配置节点、CLI 和服务商账号。节点的 `python_bin` 需要与加速器匹配的 PyTorch。NVIDIA 使用 CUDA，沐曦使用提供 torch.cuda 接口的 MACA 环境，昇腾使用 torch_npu。需要设备同步、峰值内存统计和题目所用的张量操作。没有加速器时不能将 CPU 成绩计入这十题。

使用 [三厂商自检配置](../configs/jobs/infra10-check.toml) 时，先把 [节点模板](../configs/targets.example.toml) 中对应的三项复制到 `configs/targets.toml` 并替换主机、镜像、挂载与设备号。保留三个节点名。先检查单题，再扩大范围。

```bash
python3 -m ibench run -f configs/jobs/infra10-check.toml --config configs/targets.toml \
  --task kernel/row_int8
```

要在三厂商上运行真实模型，复制 [infra10.toml](../configs/jobs/infra10.toml) 到同一目录，在 `[job]` 中把 `targets` 换成自检配置的三个名称，并用 `--config configs/targets.toml` 指向真实节点。确认预览后移除 `--plan`。这会启动计费模型。只使用 NVIDIA 三卡时沿用原来的节点名和 [NVIDIA 模板](../configs/targets.nvidia.toml)。

## 如何看出 Agent 适配了硬件

1. 固定任务、模型版本、Agent 版本和预算，在 A、B 两种硬件上分别从起点独立做题。正式实验建议把 `n_attempts` 提高到至少 3，记录每次通过率和延迟。
2. 将 A 上得到的完整 `submission/` 和 B 上得到的完整 `submission/` 分别用 `verify` 在 A、B 两台机器上重测。核对 `submission_hash` 和 `task_hash`，同时保留无法跨设备运行的记录。
3. 固定目标 B，比较 A 版与 B 版在 B 上的时间。若 B 版在 B 上稳定更快，再反向对照 A。这个比较能排除两张卡绝对性能不同造成的误读。只报告可移植样本的加速比时，还要列出移植失败的比例。

```bash
# 把路径换成一次实际提交；两份不同的提交要各执行一次
python3 -m ibench verify --task system/moe_top2 --submission path/to/submission \
    --config configs/targets.toml --targets rtx4090,a100
```

## 评分和复盘

- 每题 3 组公开形状与 4 组隐藏形状，集合不相交。仅 `eval/verify.py` 持有隐藏形状和种子。每次调用都用新的确定性输入，起始实现和候选得到相同数据，交替先后执行。
- [公共评测器](../src/ibench/kits/tensor_task.py) 检查设备、形状、类型、所有返回值及输入是否被修改。整数严格相等。浮点要求 atol 0.003、rtol 0.01 且相对 L2 误差不超过 0.005。掩码和分页填充严格为零，解码缓存逐项一致。
- 每组先预热和校验一次。`test` 只做校验，`bench` 和 `profile` 测 3 对样本，终评测 3 × `repeat_runs` 对，默认 9 对。单次耗时使用主机时钟，开始前同步设备，结束前等待全部设备工作完成。输入生成和校验在计时区外。
- 每组取起始延迟中位数除以候选延迟中位数，4 个比值等权取几何平均。全部通过才得分，1× 表示与起点持平。参考实现用于检查评测流程，不保证在每一台设备上更快。
- 查看每次 Trial 的 `verifier/reward.json` 中 `metrics.cases`。每个形状保留两组原始耗时、中位数、加速比和候选额外峰值 MiB。系统题还记录 `tokens_per_second`。显存限制按 PyTorch 设备分配器记录，从调用前存量扣除，含返回值。无法覆盖外部分配器，需在可信环境中复查提交。
- 未经目标真机验证时，把该平台标为待测。单机上不同负载的加速差异不能证明不同厂商设备之间的适配差异。
