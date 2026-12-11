# Ymbot E 12-DoF Parkour

基于 **Isaac Lab** 与 **Instinct-RL** 的 **Ymbot E（12 自由度双足）** 独立跑酷强化学习训练仓库，包含以下三个核心任务及其独立回放（Play）配置：

- **Target PPO**：基于深度图与目标速度指令的 PPO 跑酷基线（支持切换 FlashSAC）。
- **Target AMP**：在 Target 跑酷基础上引入基于 12 自由度腿部参考动作的 AMP/WASABI 风格先验与深度图噪声模型（支持切换 FlashSAC）。
- **PIE**：结合深度图历史与本体感觉历史的 PIE（Parkour Implicit-Explicit）跑酷任务。

本仓库完全独立，包含 Ymbot E 12-DoF 机器人 URDF/网格资产、跑酷地形与 MDP 组件、训练/回放脚本以及 AMP 所需的默认参考动作与深度噪声权重，无需依赖外部原始仓库。

---

## 任务列表

| 任务名称 | 训练环境 ID | 回放环境 ID | 默认算法 | 说明 |
| --- | --- | --- | --- | --- |
| Target PPO | `Instinct-Parkour-Target-YmbotE-12Dof-v0` | `Instinct-Parkour-Target-YmbotE-12Dof-Play-v0` | PPO（可选 `--algorithm flashsac`） | Ymbot E 目标跑酷基础变体 |
| Target AMP | `Instinct-Parkour-Target-Amp-YmbotE-12Dof-v0` | `Instinct-Parkour-Target-Amp-YmbotE-12Dof-Play-v0` | WASABI/AMP + PPO（可选 `--algorithm flashsac`） | 带腿部参考动作先验与深度噪声的跑酷变体 |
| PIE | `Instinct-Parkour-PIE-YmbotE-12Dof-v0` | `Instinct-Parkour-PIE-YmbotE-12Dof-Play-v0` | PIE / PPO | 带深度历史帧与地形高度扫描特权观测的 PIE 跑酷 |

### 机器人规格

- **驱动自由度**：12 DoF（左腿 6 关节 + 右腿 6 关节，依次为 `hip_pitch`、`hip_roll`、`hip_yaw`、`knee`、`ankle_pitch`、`ankle_roll`）。
- **资产与驱动参数**：详见 `source/instinctlab/instinctlab/assets/ymbot_e.py`；URDF 与 STL 网格位于 `source/instinctlab/instinctlab/assets/resources/ymbot_e/`。

---

## 环境安装与配置

> **重要提示**：请为本仓库使用**独立且干净**的 Conda/Python 虚拟环境，不要将其安装到已装有其他版本 `instinctlab` 的环境中，避免 Python 导入路径冲突。

### 1. 基础环境要求

- **操作系统**：Linux (Ubuntu 20.04 / 22.04)
- **硬件**：支持 Isaac Sim 的 NVIDIA GPU（推荐 RTX 3090 / 4090 及以上显存）与对应驱动
- **已验证版本组合**：
  - Python `3.11`
  - PyTorch `2.7.0+cu128`
  - Isaac Sim `5.1.0`
  - Isaac Lab `0.46.2`（基于提交 `7455d3dfe743344bbf7f0ac6385caf5884489539`）
  - Instinct-RL `1.0.2`（提交 `526055ee7ab7613de5a1e0c1803b0f2d77819a14`）

### 2. 创建环境并安装 Isaac Sim 与 Isaac Lab

参照 [Isaac Lab 官方安装指南](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) 创建 Python 3.11 环境并安装 Isaac Sim 5.1.0 与 Isaac Lab：

```bash
conda create -n ymbot_parkour python=3.11 -y
conda activate ymbot_parkour

# 安装 PyTorch（按本机 CUDA 版本选择）与 Isaac Sim 5.1.0，再安装 Isaac Lab
# 建议使用与 Isaac Sim 5.1.0 兼容的 Isaac Lab 提交：
# git clone https://github.com/isaac-sim/IsaacLab.git
# cd IsaacLab && git checkout 7455d3dfe743344bbf7f0ac6385caf5884489539
# ./isaaclab.sh --install
```

### 3. 安装 Instinct-RL

在同一个虚拟环境中安装 [Instinct-RL](https://github.com/project-instinct/instinct_rl)：

```bash
git clone https://github.com/project-instinct/instinct_rl.git
cd instinct_rl
git checkout 526055ee7ab7613de5a1e0c1803b0f2d77819a14
python -m pip install -e .
```

### 4. 安装本仓库扩展

克隆本仓库并在仓库根目录安装 `source/instinctlab`：

```bash
git clone <your-repo-url> ymbot-e-parkour
cd ymbot-e-parkour
python -m pip install -e source/instinctlab
```

### 5. 验证安装

确认 CLI 入口正常加载且 `instinctlab` 指向本仓库路径：

```bash
python -c "import importlib.util; print(importlib.util.find_spec('instinctlab').origin)"
python scripts/instinct_rl/train.py --help
```

---

## AMP 参考动作与深度噪声资源

本仓库 `data/` 目录已内置 AMP 任务运行所需的默认资源，开箱即可直接训练：

- `data/motions/yme_parkour_motion_without_run.yaml`：参考动作清单及采样权重。
- `data/motions/*.npz`：重定目标后的 Ymbot E 参考动作片段（仅加载浮动基座与 12 个腿部关节）。
- `data/ndp_unet_joint_replay.pt`：深度相机 dropout 噪声模型权重（默认校验 SHA-256 为 `e27781a0c73ad1b8171cee6432e9f6d3e7cfcddb0825c458df72b4b729f6873c`）。

如需使用外部自定义路径覆盖默认资源，可通过环境变量指定：

```bash
export YMBOT_MOTION_DIR=/absolute/path/to/your_motion_dir
export YMBOT_NDP_CHECKPOINT=/absolute/path/to/your_ndp_checkpoint.pt
```

> 若替换了深度噪声权重文件，请同步更新 `source/instinctlab/instinctlab/tasks/parkour/config/ymbot_e/ymbot_e_parkour_target_amp_cfg.py` 中的 `GEMINI2_NDP_CHECKPOINT_SHA256`。

---

## 训练指南

以下所有命令均在**仓库根目录**下执行。三个任务均使用深度相机，**即使无界面（`--headless`）训练也必须加上 `--enable_cameras`**。

### 1. 快速冒烟测试（验证环境与显卡）

```bash
# Target PPO（2 环境，2 轮迭代）
python scripts/instinct_rl/train.py --headless --enable_cameras \
  --task Instinct-Parkour-Target-YmbotE-12Dof-v0 \
  --num_envs 2 --max_iterations 2 --run_name smoke_target

# Target AMP（2 环境，2 轮迭代）
python scripts/instinct_rl/train.py --headless --enable_cameras \
  --task Instinct-Parkour-Target-Amp-YmbotE-12Dof-v0 \
  --num_envs 2 --max_iterations 2 --run_name smoke_amp

# PIE（2 环境，2 轮迭代）
python scripts/instinct_rl/train.py --headless --enable_cameras \
  --task Instinct-Parkour-PIE-YmbotE-12Dof-v0 \
  --num_envs 2 --max_iterations 2 --run_name smoke_pie
```

### 2. 正式训练示例

请根据 GPU 显存大小调整 `--num_envs`（例如 24GB 显存可从 `512` 或 `1024` 起步）：

```bash
# 1) Target PPO
python scripts/instinct_rl/train.py --headless --enable_cameras \
  --task Instinct-Parkour-Target-YmbotE-12Dof-v0 \
  --num_envs 1024 --run_name ymbot_e_target_ppo

# 2) Target AMP（默认 WASABI/PPO）
python scripts/instinct_rl/train.py --headless --enable_cameras \
  --task Instinct-Parkour-Target-Amp-YmbotE-12Dof-v0 \
  --num_envs 1024 --run_name ymbot_e_target_amp

# 3) PIE
python scripts/instinct_rl/train.py --headless --enable_cameras \
  --task Instinct-Parkour-PIE-YmbotE-12Dof-v0 \
  --num_envs 1024 --run_name ymbot_e_pie
```

### 3. 可选算法与常用参数

- **切换 FlashSAC**（适用于 Target 与 Target AMP，单卡训练）：
  ```bash
  python scripts/instinct_rl/train.py --headless --enable_cameras \
    --task Instinct-Parkour-Target-YmbotE-12Dof-v0 \
    --algorithm flashsac --num_envs 512 --run_name ymbot_e_target_flashsac
  ```
- **恢复训练（Resume / Fine-tune）**：
  ```bash
  python scripts/instinct_rl/train.py --headless --enable_cameras \
    --task Instinct-Parkour-Target-Amp-YmbotE-12Dof-v0 \
    --num_envs 1024 --resume \
    --load_run /absolute/path/to/logs/instinct_rl/<exp_name>/<run_dir> \
    --checkpoint model_1000.pt
  ```
- **自定义日志目录**：默认保存于 `logs/instinct_rl/<experiment_name>/<timestamp>_<run_name>`，可通过 `--logroot /path/to/logs` 覆盖。
- **训练录屏**：附加 `--video --video_length 200 --video_interval 2000`。
- **多卡分布式训练（PPO/AMP/PIE）**：使用 `torchrun` 启动（脚本会自动检测 `LOCAL_RANK` 并启用 `--distributed`）：
  ```bash
  python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 \
    scripts/instinct_rl/train.py --headless --enable_cameras \
    --task Instinct-Parkour-Target-YmbotE-12Dof-v0 --num_envs 1024
  ```

---

## 策略回放与导出

使用对应任务的 `-Play-v0` 环境 ID 加载训练好的检查点进行可视化回放：

```bash
# 回放 Target PPO 检查点
python scripts/instinct_rl/play.py --enable_cameras \
  --task Instinct-Parkour-Target-YmbotE-12Dof-Play-v0 \
  --num_envs 1 \
  --load_run /absolute/path/to/run_dir \
  --checkpoint model_1000.pt

# 回放 Target AMP 检查点
python scripts/instinct_rl/play.py --enable_cameras \
  --task Instinct-Parkour-Target-Amp-YmbotE-12Dof-Play-v0 \
  --num_envs 1 \
  --load_run /absolute/path/to/run_dir \
  --checkpoint model_1000.pt

# 回放 PIE 检查点
python scripts/instinct_rl/play.py --enable_cameras \
  --task Instinct-Parkour-PIE-YmbotE-12Dof-Play-v0 \
  --num_envs 1 \
  --load_run /absolute/path/to/run_dir \
  --checkpoint model_1000.pt
```

常用回放选项：
- `--no_resume`：不加载检查点，使用随机初始化策略预览场景与机器人动作。
- `--headless --video --video_length 500`：无界面录制回放视频至 `<run_dir>/videos/play/`。
- `--exportonnx`：单环境（`--num_envs 1`）下将策略导出为 ONNX 模型至 `<run_dir>/exported/`。

---

## 项目结构

```text
ymbot-e-parkour/
├── data/                                          # AMP 默认参考动作与深度噪声权重
│   ├── motions/
│   │   ├── yme_parkour_motion_without_run.yaml
│   │   └── *.npz
│   └── ndp_unet_joint_replay.pt
├── scripts/
│   └── instinct_rl/
│       ├── train.py                               # 训练入口（PPO / AMP / PIE / FlashSAC）
│       ├── play.py                                # 策略回放、录屏与 ONNX 导出入口
│       └── cli_args.py                            # Instinct-RL CLI 参数解析
└── source/
    └── instinctlab/
        ├── setup.py                               # Python 包安装脚本
        ├── config/extension.toml                  # Isaac Lab 扩展元数据
        └── instinctlab/
            ├── assets/
            │   ├── ymbot_e.py                     # Ymbot E 12-DoF 关节、驱动与物理参数
            │   └── resources/ymbot_e/             # URDF 与 STL 网格文件
            ├── tasks/parkour/
            │   ├── config/
            │   │   ├── parkour_env_cfg.py         # 跑酷基础环境配置
            │   │   └── ymbot_e/                   # 三个 Ymbot E 任务与 Agent 配置
            │   │       ├── __init__.py
            │   │       ├── ymbot_e_parkour_target_ppo_cfg.py
            │   │       ├── ymbot_e_parkour_target_amp_cfg.py
            │   │       ├── ymbot_e_parkour_pie_cfg.py
            │   │       └── agents/
            │   └── mdp/                           # 奖励、指令、课程、事件与终止项
            ├── algorithms/                        # FlashSAC 等算法实现
            ├── motion_reference/                  # AMP 参考动作管理与镜像增强
            ├── sensors/                           # 深度相机与高度扫描等传感器封装
            ├── terrains/                          # 跑酷程序化地形生成
            └── utils/                             # 噪声模型与 Instinct-RL 环境封装
```

---

## 常见问题

1. **忘记 `--enable_cameras` 导致报错**：三个任务均包含深度相机传感器，无论是否开启 `--headless` 都必须传入 `--enable_cameras`。
2. **首次启动耗时较长**：首次运行会将 Ymbot E URDF 转换为 USD 并编译物理/渲染着色器，属于正常现象，后续启动会显著加快。
3. **显存不足（OOM）**：适当降低 `--num_envs`（例如从 `1024` 降至 `512` 或 `256`）。
4. **模块导入冲突**：请通过 `python -c "import instinctlab; print(instinctlab.__file__)"` 确认导入的是当前仓库的 `source/instinctlab/instinctlab/__init__.py`。

---

## 许可证说明

本仓库目前沿用原项目根许可证 `LICENSE`（CC BY-NC 4.0，限制商业用途；部分子模块保留其原有版权与开源协议声明）。公开发布前，请权利人确认代码、Ymbot E 机器人模型文件、参考动作数据（`data/motions/`）及深度噪声模型权重（`data/ndp_unet_joint_replay.pt`）的对外再分发授权，并按需调整最终开源许可证。
