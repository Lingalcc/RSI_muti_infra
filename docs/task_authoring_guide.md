# 任务开发指南：如何编写 Kernel / KV Cache / 联合优化任务

`ibench` 遵循 **“核心引擎零业务硬编码”** 的设计哲学（参考 Terminal-Bench `Harbor`）。无论你要评测单算子 Triton/CUDA/AscendC、有状态 Paged KV Cache 量化淘汰，还是对 `vLLM` / `SGLang` 真实推理引擎打补丁做联合优化，都只需在 `benchmarks/<category>/<task_name>/` 下新建一个标准任务目录，**无需修改 `src/ibench/core/` 中的任何核心代码**。

---

## 1. 标准任务目录结构（`Harbor-Infra Task Spec v1`）

```text
benchmarks/<category>/<task_name>/
├── task.toml                # 【必填】声明式元数据、可编辑文件白名单、预算与硬件需求
├── instruction.md           # 【必填】提供给 Agent 阅读的任务说明书
├── workspace/               # 【必填】暴露给 Agent 的初始代码工作区（含可编辑文件与只读接口文件）
├── baseline/                # 【推荐】用于同机实时测速校准与真值生成的参考基线（Agent 不可见）
├── eval/                    # 【必填】评测脚本目录（物理隔离，Agent 全程不可见）
│   ├── dev_eval.py          # 盘中反馈脚本：响应 Agent 的 `ibench-dev-eval --mode test|bench|profile`
│   └── verify.py            # 终评 Verifier 脚本：使用隐藏 Shape/随机种子进行最终验证并输出 reward.json
└── solution/                # 【强烈推荐】Oracle 参考优化实现，供 `ibench tasks check` 自动验题
```

---

## 2. `task.toml` 字段详解

```toml
schema_version = "1.0"

[task]
id = "kv_cache/my_custom_task"                 # 全局唯一任务 ID
title = "任务中文或英文标题"
category = "kv_cache"                          # 分类标签：如 "kernel" | "kv_cache" | "joint"
difficulty = "medium"                          # "easy" | "medium" | "hard"
supported_platforms = ["nvidia", "metax", "ascend"]

[workspace]
# Agent 唯一允许新建或修改的相对路径通配符；修改此范围外的文件会直接触发 Anti-Hack 判负
editable_globs = ["solution.py", "kernels/**/*"]
# 静态 AST 禁止在候选 Python 代码中出现的函数/方法调用（例如禁止直接调某个高层原生算子偷懒）
forbidden_calls = ["os.system", "subprocess.Popen", "F.rms_norm"]

[agent_budget]
timeout_sec = 900.0                            # Agent 单次 Trial 最大总运行秒数
max_dev_evals = 15                             # 允许盘中调用 `ibench-dev-eval` 的最大次数

[verifier]
timeout_sec = 180.0                            # 单次硬件评测超时秒数（超时会自动 SIGKILL 进程组或销毁容器）
repeat_runs = 3                                # 终评重复测速轮数（建议在 verify.py 中取中位数抗抖动）

[environment]
requires_accelerator = true
min_vram_mb = 8192
# 若任务需要读取大体积模型权重或长序列 KV Trace，在此声明宿主机/云实例上的只读共享目录
shared_readonly_mounts = ["/root/data/models/Qwen2.5-7B"]
```

---

## 3. 编写 `eval/dev_eval.py` 与 `eval/verify.py`

当评测触发时，运行时会在目标硬件节点的隔离沙箱工作目录（`cwd`）下准备好以下目录布局，并将 `ibench.kits` 自动注入 `PYTHONPATH`（**目标机器无需预装 `ibench`**）：

- `./candidate/`：Agent 当前提交的 `workspace/` 副本
- `./baseline/`：任务的 `baseline/` 副本
- `./eval/`：在盘中 `dev-eval` 阶段**仅含** `dev_eval.py`（物理不含 `verify.py`）；在终评阶段含 `verify.py`

### 3.1 直接复用 `ibench.kits` 跨硬件辅助工具包

`ibench.kits` 已封装好跨硬件自适应计时与数值对比：
- `load_python_module(alias, path, search_dir=...)`：无命名冲突地动态加载 `baseline` 与 `candidate` 模块；
- `check_numerical_close(cand_out, ref_out, atol=..., rtol=..., min_cosine_sim=...)`：同时校验 NaN/Inf、最大绝对误差、最大相对误差与余弦相似度（支持 PyTorch Tensor 与普通嵌套数组）；
- `benchmark_callable(fn, warmup_iters=5, rep_iters=25, flush_l2=True)`：
  - 在 **NVIDIA CUDA / 沐曦 MACA** 上自动执行 64MB L2 Cache 冲刷 + `torch.cuda.Event` 硬件计时 + 显存峰值统计；
  - 在 **华为昇腾 Ascend NPU** 上自动调用 `torch.npu.Event` + L2 冲刷 + HBM 峰值统计；
  - 在 **无卡 CPU 联调环境** 下自动降级为高精度 `perf_counter` 统计中位数与 P95 延迟。

### 3.2 输出 JSON 契约

1. **`eval/dev_eval.py --mode <test|bench|profile> --output outputs/feedback.json`**：
   ```json
   {
     "passed": true,
     "stages": {
       "compile_passed": true,
       "correctness_passed": true,
       "constraints_passed": true
     },
     "metrics": {
       "baseline_latency_ms": 1.24,
       "candidate_latency_ms": 0.48,
       "speedup": 2.58,
       "peak_memory_mb": 128.0
     },
     "diagnostics": [],
     "profiler_hints": ["可选：在 --mode profile 时返回给 Agent 的性能瓶颈提示"]
   }
   ```

2. **`eval/verify.py --repeat 3 --output outputs/reward.json`**：
   ```json
   {
     "passed": true,
     "reward": 2.58,
     "stages": {
       "compile_passed": true,
       "correctness_passed": true,
       "constraints_passed": true
     },
     "metrics": {
       "baseline_latency_ms": 1.24,
       "candidate_latency_ms": 0.48,
       "speedup": 2.58
     },
     "diagnostics": []
   }
   ```

---

## 4. 三类典型任务设计建议（对照内置样板题）

1. **Kernel 优化（参考 `benchmarks/kernel/rmsnorm_residual_fused`）**
   - `dev_eval.py` 使用 1~2 组常规对齐尺寸；`verify.py` 务必加入**非 2 次幂 / 未对齐尾块尺寸**（如 `17 × 127`）及全新随机种子，防止 Agent 硬编码 Grid/Block 或缓存输出。
2. **KV Cache 优化（参考 `benchmarks/kv_cache/paged_kv_int8_quant`）**
   - 在 `stages.constraints_passed` 中对**显存压缩比**（如 `kv_memory_ratio <= 0.35` 或峰值显存上限）和**长序列多步累计余弦相似度**设硬门禁，未达标时 `passed = false`，通过门禁后以解码吞吐加速比作为 `reward`。
3. **联合优化 / 推理引擎级优化（参考 `benchmarks/joint/mini_decode_pipeline`）**
   - **轻量自包含模式**：在 `workspace/` 放入完整的子系统多文件代码（如 `rope_op.py` + `kv_store.py` + `pipeline.py`），考察 Agent 跨模块协同重构布局与融合算子的能力。
   - **重型引擎补丁模式（vLLM / SGLang）**：将基础引擎代码与模型权重放在宿主机/云实例只读共享目录（如 `/root/data`），`workspace/` 仅放允许修改的内核插件或 Git Patch，在 `eval/` 中创建临时软链/`git worktree` 运行压测脚本采集 TTFT、TPOT 与吞吐。

---

## 5. 新题入库前的标准自检流程

每次写完新题目后，运行一条命令即可验证题目目录契约、只读边界以及 `solution/` Oracle 解是否正常通过：

```bash
PYTHONPATH=src python3 -m ibench tasks check --filter "your_category/your_task" --target local_cpu
```
