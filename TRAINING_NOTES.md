# Ymbot E 12-DoF Parkour 独立仓库整理与上楼梯训练调优记录

本文档记录了将 Ymbot E 12-DoF 跑酷任务独立为 `/home/ps/lpl/ymbot-e-parkour` 仓库后的代码修复、训练排查、奖励调优以及最终实现连续上楼梯的完整过程。

---

## 一、独立仓库提取与工程修复

1. **彻底隔离旧仓库**
   - 将三个 Ymbot E 12-DoF 跑酷任务（`Instinct-Parkour-Target-YmbotE-12Dof-v0`、`Instinct-Parkour-Target-Amp-YmbotE-12Dof-v0`、`Instinct-Parkour-PIE-YmbotE-12Dof-v0` 及对应 `-Play-v0`）独立至 `/home/ps/lpl/ymbot-e-parkour`。
   - 清理全部 G1 / Unitree / 硬编码本地路径引用；内置 AMP 所需的参考动作（`data/motions/`）与深度噪声模型（`data/ndp_unet_joint_replay.pt`）。
   - 更新 `source/instinctlab/config/extension.toml` 元数据并编写完整中文 `README.md`。

2. **实机 GPU 验证中定位并修复的问题**
   - **AMP 空 link 镜像增强崩溃**（`source/instinctlab/instinctlab/motion_reference/motion_reference_manager.py`）：仅使用 12 自由度关节参考（`num_link_to_ref == 0` 且 `symmetric_augmentation_link_mapping=None`）时，`_symmetric_augment_reference_data` 仍尝试对空 link 张量做索引。已加上 `if self.num_link_to_ref > 0:` 保护。
   - **AMP Play 模式 `reset_robot_joints` 报错**（commit `9678463`，`ymbot_e_parkour_target_ppo_cfg.py`）：AMP 将 `self.events.reset_robot_joints` 设为 `None`，父类 `YmbotEParkourRoughEnvCfg_PLAY.__post_init__` 直接访问其 `.params` 导致 `AttributeError`。已补充判空保护。
   - **`play.py` 无界面录屏与地形过滤**（commits `3017b67`、`abbf501`、`930a893`）：
     - 移除录屏结束后强制调用 `code -r` 的行为，改为打印保存路径，避免无 VS Code CLI 环境报错。
     - 新增 `--terrain_types` 参数（支持 `stairs` 或逗号分隔子地形名），同步过滤 `terrain_generator.sub_terrains`、`commands.base_velocity.velocity_ranges` 与 `random_velocity_terrain`。
     - 确认地形方向定义：`pyramid_stairs` / `pyramid_stairs_high` 为正金字塔（出生在高台、向外走是**下楼梯**）；`pyramid_stairs_inv` / `pyramid_stairs_inv_high` 为倒金字塔（出生在低坑、向外走是**上楼梯**）。

---

## 二、上楼梯训练调优过程

### 阶段 1：AMP 从零训练（`amp_5k`，0 → 2587 轮）
- **现象**：平地走路都学不会，原地站立、`terrain_levels` 卡在 `0.15`。
- **原因**：`YmbotEAmpSafeResumePolicyCfg` 是为加载已训好的 PPO 底模做微调设计的，把 `hip_pitch` 探索上限锁在 `0.12`、`hip_yaw` 锁在 `0.08`、`entropy_coef = 0.003`，从零训练无法探索出迈步动作。

### 阶段 2：基于 20k 底模续训 AMP（`amp_from_20k`，20000 → 40000 轮）
- **现象**：全地形 Play 65% 跑满 500 步、平地和下楼流畅（前进 `6.4~9.1 m`），但在 `pyramid_stairs_inv` 上**没有抬腿上楼**。
- **原因**：检查奖励表发现，上楼核心抬腿/跨步奖励在默认配置中权重全为 `0.0`（`adaptive_uphill_swing_clearance`、`uphill_forward_foot_placement`、`uphill_trailing_foot_swing`、`uphill_stalled_foothold_penalty`、`swing_foot_clearance`）。

### 阶段 3：AMP 开启上楼奖励与反原地踏步调整（`amp_upstairs_ft` → `amp_upstairs_v2`，40000 → 50000 轮）
- **修改**（commits `5dc23e5`、`b583741`）：
  - 开启上楼奖励并压低常驻存活分（`is_alive: 3.0 -> 0.5`、`dont_wait: -1.0 -> -3.0`、`uphill_base_lift: 2.0`、`uphill_forward_progress: 3.0`）。
  - 楼梯 `lin_vel_x` 速度下限从 `0.16` 提高至 `0.35 m/s`，避免零速时白嫖指数速度跟踪分。
  - 放宽 AMP `hip_pitch`（`0.12 -> 0.25`）与 `knee`（`0.24 -> 0.32`）探索上限。
- **实测结果（`model_50000.pt`）**：上楼梯仍为 `0 / 8`，在台阶前停住或刚抬 `5~6 cm` 就触发踝限位重置。原因之一是 AMP 参考动作库（`data/motions/`）只有平地步态，判别器持续将腿部动作拉回低抬脚姿态。

### 阶段 4：切换纯 Target PPO 续训与逐帧根因诊断（`ppo_upstairs_from_40k`，40000 → 50000 轮）
- **修改**（commit `f49dbe6`）：将上楼奖励迁移至纯 Target PPO（`ymbot_e_parkour_target_ppo_cfg.py`），摆脱平地 AMP 判别器约束，基于仓库内 `model_40000.pt` 续训 10000 轮。
- **实测结果**：`terrain_levels` 升至 `3.53`，但上楼梯仍 `0 / 8`——所有环境都稳定走到 `1.44 ~ 1.53 m`（第一级台阶立面）后全部在第 205～221 步终止。
- **逐帧诊断定位真正死因**：
  - 全部 4 个环境触发的是 **`root_height`**（撞台阶后下蹲摔倒），而非脚踝限位。
  - **最大抬脚高度 `max_foot_lift` 仅有 `2.3 ~ 4.0 cm`**，低于最低一级台阶高度（`5 ~ 16 cm`），机器人以“拖地步态”直接顶死在第一级台阶立面。
  - 根本原因是全局抬脚奖励 `swing_foot_clearance.weight = 0.0`，而 `uphill_forward_foot_placement` 需要先踩上台阶才有值，形成**零梯度死锁**（整个 10000 轮保持 `0.0000`）。

### 阶段 5：开启全局摆动脚抬高奖励，实现连续上楼梯突破（`ppo_upstairs_clearance`，50000 → 56000 轮）
- **修改**（commit `8dc457f`）：
  - `ymbot_e_parkour_target_ppo_cfg.py`：
    - `swing_foot_clearance`：`weight: 0.0 -> 2.5`，`target_height = 0.16`，`std = 0.08`（提供从 3 cm 到 16 cm 全程平滑正梯度）。
    - `feet_air_time`：`weight: 0.3 -> 1.0`（彻底打破拖地步态）。
    - `adaptive_uphill_swing_clearance`：`weight: 1.0 -> 2.0`，`base_target_height = 0.14`，`std = 0.10`。
  - `agents/instinct_rl_ppo_cfg.py`：
    - `entropy_coef: 0.006 -> 0.01`，`save_interval = 2000`。
- **实测结果（`model_56000.pt`，8 环境 × 500 步 / 10 秒，仅统计重置前）**：
  - `Curriculum/terrain_levels` 升至 **`3.87`**，`time_out` 存活率 **`50.4%`**，`root_height` 跌倒终止率降至 **`2.65%`**。
  - 上楼梯 Play 实测：**`7 / 8` 跑满全部 500 步不摔**（此前 `0 / 8`）。
  - 抬脚高度从 `2.3 ~ 4.0 cm` 提升至 **`15 ~ 18 cm`**（连续爬楼累计 **`56 ~ 69 cm`**）。
  - 典型连续爬升：
    - `env 3`：前进 **`3.55 m`**，质心从 `0.09 m` 连续爬升至 **`0.64 m`（`+0.55 m`）**，完整爬出深楼梯坑。
    - `env 0`：前进 **`3.51 m`**，质心从 `0.21 m` 连续爬升至 **`0.65 m`（`+0.44 m`）**。

---

## 三、保留权重与复现指令

仓库日志目录中已清理所有中间旧权重，仅保留最新验证通过的权重文件：
`logs/instinct_rl/ymbot_e_parkour/20261214_224612_ppo_upstairs_clearance_from20261214_171801/model_56000.pt`

### 回放上楼梯效果
```bash
cd /home/ps/lpl/ymbot-e-parkour
conda activate sim51

PYTHONPATH=/home/ps/lpl/ymbot-e-parkour/source/instinctlab \
python scripts/instinct_rl/play.py --enable_cameras \
  --task Instinct-Parkour-Target-YmbotE-12Dof-Play-v0 \
  --num_envs 4 \
  --terrain_types pyramid_stairs_inv \
  --load_run /home/ps/lpl/ymbot-e-parkour/logs/instinct_rl/ymbot_e_parkour/20261214_224612_ppo_upstairs_clearance_from20261214_171801 \
  --checkpoint model_56000.pt
```

### 基于 `model_56000.pt` 继续训练
```bash
cd /home/ps/lpl/ymbot-e-parkour
conda activate sim51

PYTHONPATH=/home/ps/lpl/ymbot-e-parkour/source/instinctlab \
python scripts/instinct_rl/train.py --headless --enable_cameras \
  --task Instinct-Parkour-Target-YmbotE-12Dof-v0 \
  --num_envs 1024 --max_iterations 10000 \
  --resume \
  --load_run /home/ps/lpl/ymbot-e-parkour/logs/instinct_rl/ymbot_e_parkour/20261214_224612_ppo_upstairs_clearance_from20261214_171801 \
  --checkpoint model_56000.pt \
  --run_name ppo_upstairs_next
```
