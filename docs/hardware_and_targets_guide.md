# 硬件节点与异构平台接入指南（本地服务器 / 云容器 / NV / 沐曦 / 昇腾）

`ibench` 将**连接方式（`transport`）**与**沙箱隔离方式（`sandbox`）**设计为完全正交的 `2 × 2` 组合，使同一套题目和同一个 Agent 可以在**个人开发机、机房本地 Linux 物理服务器、开启了 Docker 选项的云算力容器实例**上无缝切换。

---

## 1. 四种运行模式对照表

| 场景 | `transport` | `sandbox` | 适用机器形态 |
| :--- | :---: | :---: | :--- |
| **本机轻量开发 / 无 Docker 权限本地服务器** | `local` | `process` | 在本机（如 WSL2 + RTX 4060 Laptop）或实验室共享 Linux 服务器上直接指定 Conda/Venv 的 `python_bin` 跑测评 |
| **本地 Linux 物理服务器（Harbor 级强隔离）** | `local` | `docker` | 代码直接部署在装有 Docker 的本地 Linux 服务器上，每轮评测自动拉起干净容器并透传单张加速卡 |
| **机房内网多卡 Linux 服务器（远程调度）** | `ssh` | `docker` 或 `process` | 控制端与 Agent 跑在笔记本上，通过局域网 SSH 连到内网 8 卡服务器，内核 `flock` 自动分配空闲卡号 |
| **云算力平台实例（支持开启 `Docker容器` 开关）** | `ssh` | `docker`（推荐）或 `process` | 创建云实例时打开 `Docker容器` 选项并挂载 `/root/data` 只读共享存储卷，通过 SSH 远程拉起隔离评测容器 |

> **零预装特性**：目标 SSH 服务器或 Docker 镜像内**不需要安装 `ibench`**，甚至不需要 `rsync`；只需要基础 Linux `tar`、`python3` 以及对应硬件的 PyTorch/SDK 镜像环境即可。

---

## 2. 配置自己的 `configs/targets.toml`

先复制示例模板：
```bash
cp configs/targets.example.toml configs/targets.toml
```
（注：`configs/targets.toml` 已加入 `.gitignore`，避免误提交你的服务器 IP 和用户名）。

### 2.1 配置本机或本地 Linux 物理服务器

- **如果你直接把本项目放在本地 Linux 服务器上运行**：
  ```toml
  [targets.my_local_server]
  platform = "nvidia"                    # 或 "metax" / "ascend"
  transport = "local"
  sandbox = "docker"                     # 若无 docker 权限可改为 "process" 并配置 python_bin
  docker_image = "nvcr.io/nvidia/pytorch:24.09-py3"
  device_ids = [0, 1, 2, 3]              # 多卡自动按空闲锁分配
  shared_mounts = ["/data/models:/root/data:ro"]
  ```

- **如果你在笔记本开发，通过内网 SSH 连到机房本地 Linux 服务器**：
  只需把上面配置中的 `transport = "local"` 改为：
  ```toml
  transport = "ssh"
  ssh_host = "192.168.1.100"
  ssh_port = 22
  ssh_user = "your_user"
  ssh_key_path = "~/.ssh/id_ed25519"
  ```
  建议提前配置好 SSH 免密登录（`ssh-copy-id -i ~/.ssh/id_ed25519 -p 22 your_user@192.168.1.100`），框架默认以 `BatchMode=yes` 非交互安全连接。

### 2.2 配置云算力平台容器实例

在云算力平台创建容器实例时：
1. **开启 `Docker容器` 选项**（若希望使用 `sandbox = "docker"` 获得每次评测完全干净的容器环境；若未开启该选项，将 `sandbox` 设为 `"process"` 同样可以直接在云实例自身的预置镜像环境中运行！）。
2. **存储配置**：系统盘（如 30GB）无需放大文件；将大模型权重和数据集挂载到 **共享存储卷 `/root/data`** 并勾选 **`只读模式`**，然后在 `targets.toml` 中配置 `shared_mounts = ["/root/data:/root/data:ro"]`。
3. 填入平台提供的 SSH 地址与端口后，运行体检命令验证：
   ```bash
   PYTHONPATH=src python3 -m ibench doctor --config configs/targets.toml --target cloud_a100_docker
   ```

---

## 3. 渐进扩展异构硬件平台（NV / 沐曦 MetaX / 华为昇腾 Ascend）

框架在 `src/ibench/plugins/hardware/` 下已经内置了四个硬件插件：

| 平台标识 (`platform`) | 插件文件 | 单卡可见性环境变量 | Docker 设备透传参数 |
| :--- | :--- | :--- | :--- |
| `cpu_mock` | `plugins/hardware/cpu_mock.py` | `IBENCH_MOCK_VISIBLE_DEVICES` | `-e IBENCH_MOCK_VISIBLE_DEVICES=<id>` |
| `nvidia` | `plugins/hardware/nvidia.py` | `CUDA_VISIBLE_DEVICES` | `--gpus device=<id>` |
| `metax`（沐曦） | `plugins/hardware/metax.py` | `MACA_VISIBLE_DEVICES` | `--device=/dev/mxcd --device=/dev/dri` |
| `ascend`（昇腾） | `plugins/hardware/ascend.py` | `ASCEND_RT_VISIBLE_DEVICES` | `--device=/dev/davinci<id> --device=/dev/davinci_manager ...` |

### 后续拿到具体沐曦 / 昇腾机器或新增其他芯片（如寒武纪 / 摩尔线程）时如何演进？

1. **第一步：先跑 `doctor` 验证环境探针**
   配好 `targets.toml` 中的 `env_init_cmds`（例如昇腾 `"source /usr/local/Ascend/ascend-toolkit/set_env.sh"` 或沐曦 `"source /opt/maca/env.sh"`），执行 `ibench doctor --target ascend_910b_server`，确认 `torch_npu` / `mcPytorch` / 编译器（`bisheng` / `mxcc`）能被正常识别并写入 `HARDWARE_CONTEXT.json`。
2. **第二步：按需增强对应薄插件或 `kits`**
   - 若需要新增全新的硬件平台（例如摩尔线程 `musa`），只需复制 `metax.py` 新建 `src/ibench/plugins/hardware/musa.py`，加上 `@register_hardware_plugin` 装饰器并在 `plugins/hardware/__init__.py` 中导入即可，**核心调度引擎无需改动**。
   - 若后续需要对接厂商深度硬件性能分析器（如 NVIDIA `ncu`、沐曦 `mcProfiler`、昇腾 `msprof`），只需在 `src/ibench/kits/` 中新增可选的 Profiler 摘要解析函数供题目的 `dev_eval.py --mode profile` 调用即可。
