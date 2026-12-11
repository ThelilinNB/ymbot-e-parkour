"""Sub-module containing Flat-Patch based velocity command generators."""

# 中文导读：本文件实现基于平坦 patch 的位姿/速度命令生成器，用于给 parkour 任务采样可行目标和速度指令。

from __future__ import annotations

import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import quat_apply_inverse, wrap_to_pi, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .commands_cfg import PoseVelocityCommandCfg


class PoseVelocityCommand(CommandTerm):
    """Velocity command based on the 2D flat patch command generator."""
    # 中文说明：基于平坦 patch 的位姿/速度命令生成器，用于为机器人采样可到达目标。

    cfg: PoseVelocityCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: PoseVelocityCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # 中文说明：内部辅助函数 `__init__`，用于拆分 parkour 主流程中的局部计算步骤。
        # 初始化 CommandTerm 父类：这里会拿到 env、device、num_envs，并建立命令重采样的基础状态。
        super().__init__(cfg, env)

        # 取出机器人 articulation。后面要用 root 位姿/速度，把世界系目标转换成机体系速度命令。
        self.robot: Articulation = env.scene[cfg.asset_name]

        # 下面这些 buffer 都按 num_envs 预分配，避免每个 step 反复创建张量。
        # pos_command_w / heading_command_w：世界坐标系下的目标位置和朝向。
        self.pos_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_command_w = torch.zeros(self.num_envs, device=self.device)
        # pos_command_b / heading_command_b：转换到机器人 base 坐标系后的目标，策略更容易学习。
        self.pos_command_b = torch.zeros_like(self.pos_command_w)
        self.heading_command_b = torch.zeros_like(self.heading_command_w)
        # vel_command_b：最终给策略看的速度命令 [vx, vy, wz]，位于 base frame。
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        # heading_target 是中间变量，用来把目标点方向转换成 yaw 角速度。
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        # max_command_b 保存本次重采样得到的速度上限，后续会根据距离衰减成当前速度命令。
        self.max_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        # is_standing_env 标记哪些环境本轮命令是“站立不走”，奖励和扰动会用到。
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # metrics 用于训练日志，记录速度误差和指数形式的跟踪得分。
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tracking_exp_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tracking_exp_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        # Episode-integrated positive command and actual forward velocity.
        # Their ratio lets the terrain curriculum distinguish genuine forward
        # progress from a stable policy that merely steps in place.
        self.metrics["command_forward_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["actual_forward_vel"] = torch.zeros(self.num_envs, device=self.device)

        # 地形对象提供 terrain_levels/types 和 flat_patches，是目标点采样的来源。
        self.terrain: TerrainImporter = env.scene["terrain"]

        # 每个环境自己的速度采样范围。之所以按环境存，是因为不同环境可能位于不同地形类型。
        self.lin_vel_x_range = torch.zeros(self.num_envs, 2, device=self.device)
        self.lin_vel_y_range = torch.zeros(self.num_envs, 2, device=self.device)
        self.ang_vel_z_range = torch.zeros(self.num_envs, 2, device=self.device)

        # random_* 这组范围用于某些地形类型的“随机速度命令”覆盖逻辑。
        self.random_lin_vel_x_range = torch.zeros(self.num_envs, 2, device=self.device)
        self.random_lin_vel_y_range = torch.zeros(self.num_envs, 2, device=self.device)
        self.random_ang_vel_z_range = torch.zeros(self.num_envs, 2, device=self.device)
        # 只有 random_velocity_terrain 指定的地形会把这个 mask 置 True。
        self.random_velocity_indices = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # 这些是已经采样好的随机速度值，会在命令更新时按 mask 写入 vel_command_b。
        self.random_lin_vel_x = torch.zeros(self.num_envs, device=self.device)
        self.random_lin_vel_y = torch.zeros(self.num_envs, device=self.device)
        self.random_ang_vel_z = torch.zeros(self.num_envs, device=self.device)

        if self.cfg.velocity_ranges is not None:
            terrain_generator_cfg = self.terrain.cfg.terrain_generator
            # TerrainGenerator 按 sub_terrains 的 proportion 生成列，这里复现列->地形类型的映射。
            proportions = np.array([sub_cfg.proportion for sub_cfg in terrain_generator_cfg.sub_terrains.values()])
            proportions /= np.sum(proportions)

            # 找到每一列对应哪一种子地形。注意：这里不是随机抽样，而是按比例顺序铺列。
            sub_indices = []
            for index in range(terrain_generator_cfg.num_cols):
                sub_index = np.min(np.where(index / terrain_generator_cfg.num_cols + 0.001 < np.cumsum(proportions))[0])
                sub_indices.append(sub_index)
            sub_indices = np.array(sub_indices, dtype=np.int32)
            sub_terrains_names = list(terrain_generator_cfg.sub_terrains.keys())
            for key, value in self.cfg.velocity_ranges.items():
                if key in sub_terrains_names:
                    # 找到该地形类型占据哪些列，再找到当前落在这些列上的 env。
                    terrain_type_index = sub_terrains_names.index(key)
                    type_indices = np.where(sub_indices == terrain_type_index)[0]
                    for type_indice in type_indices:
                        env_indices = torch.where(self.terrain.terrain_types == type_indice)[0]
                        # 给这些 env 写入专属速度范围；后续重采样命令时直接查表。
                        self.lin_vel_x_range[env_indices, 0] = value["lin_vel_x"][0]
                        self.lin_vel_x_range[env_indices, 1] = value["lin_vel_x"][1]
                        self.lin_vel_y_range[env_indices, 0] = value["lin_vel_y"][0]
                        self.lin_vel_y_range[env_indices, 1] = value["lin_vel_y"][1]
                        self.ang_vel_z_range[env_indices, 0] = value["ang_vel_z"][0]
                        self.ang_vel_z_range[env_indices, 1] = value["ang_vel_z"][1]
                else:
                    raise RuntimeError(f"Terrain type {key} not found in the terrain generator sub-terrain names.")

            if self.cfg.random_velocity_terrain is not None:
                for key in self.cfg.random_velocity_terrain:
                    # 标记需要随机速度覆盖的地形类型，例如某些障碍需要额外速度多样性。
                    terrain_type_index = sub_terrains_names.index(key)
                    type_indices = np.where(sub_indices == terrain_type_index)[0]
                    for type_indice in type_indices:
                        env_indices = torch.where(self.terrain.terrain_types == type_indice)[0]
                        self.random_velocity_indices[env_indices] = True

        # 默认随机速度范围来自 cfg.ranges；即使没有按地形细分，也保证这些 buffer 有值。
        self.random_lin_vel_x_range[:, 0] = self.cfg.ranges.lin_vel_x[0]
        self.random_lin_vel_x_range[:, 1] = self.cfg.ranges.lin_vel_x[1]
        self.random_lin_vel_y_range[:, 0] = self.cfg.ranges.lin_vel_y[0]
        self.random_lin_vel_y_range[:, 1] = self.cfg.ranges.lin_vel_y[1]
        self.random_ang_vel_z_range[:, 0] = self.cfg.ranges.ang_vel_z[0]
        self.random_ang_vel_z_range[:, 1] = self.cfg.ranges.ang_vel_z[1]

        # 从地形里取可落脚/可作为目标的平坦 patch。
        # 这些 patch 是 TerrainGenerator 预采样好的，不是在 command step 里重新搜索。
        if "target" not in self.terrain.flat_patches:
            raise RuntimeError(
                "The terrain-based command generator requires a valid flat patch under 'target' in the terrain."
                f" Found: {list(self.terrain.flat_patches.keys())}"
            )
        # valid targets: (terrain_level, terrain_type, num_patches, 3)
        self.valid_targets: torch.Tensor = self.terrain.flat_patches["target"]

    def __str__(self) -> str:
        """内部辅助函数 `__str__`，用于拆分 parkour 主流程中的局部计算步骤。"""
        msg = "PositionCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired base velocity command in the base frame. Shape is (num_envs, 3)."""
        # 中文说明：command 函数，负责 parkour 任务中的对应计算或配置逻辑。
        return self.vel_command_b

    @property
    def pose_command(self) -> torch.Tensor:
        """The desired base pose command in the base frame. Shape is (num_envs, 3)."""
        # 中文说明：pose_command 函数，负责 parkour 任务中的对应计算或配置逻辑。
        return torch.cat([self.pos_command_b[:, :2], self.vel_command_b[:, 0:1]], dim=1)

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        """内部辅助函数 `_update_metrics`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # 日志指标按 episode 累加，所以每步都除以最大命令步数/最大 episode 长度做归一。
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        # 线速度误差：命令 xy 速度和机器人实际 base-frame xy 速度的欧氏距离。
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_command_step
        )
        # yaw 角速度误差：命令 wz 和实际 root angular velocity z 的绝对差。
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_command_step
        )
        # 指数跟踪奖励形式的日志，误差越小越接近 1。
        lin_vel_error = torch.sum(
            torch.square(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2]),
            dim=1,
        )
        self.metrics["tracking_exp_vel_xy"] += (
            torch.exp(-lin_vel_error / self.cfg.lin_vel_metrics_std**2) / self._env.max_episode_length
        )
        angular_vel_error = torch.square(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2])
        self.metrics["tracking_exp_vel_yaw"] += (
            torch.exp(-angular_vel_error / self.cfg.ang_vel_metrics_std**2) / self._env.max_episode_length
        )
        self.metrics["command_forward_vel"] += (
            torch.clamp(self.vel_command_b[:, 0], min=0.0) / self._env.max_episode_length
        )
        self.metrics["actual_forward_vel"] += (
            torch.clamp(self.robot.data.root_lin_vel_b[:, 0], min=0.0) / self._env.max_episode_length
        )

    def _resample_command(self, env_ids: Sequence[int]):
        """内部辅助函数 `_resample_command`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # 为每个 env 从当前子地形的 flat target patch 中随机挑一个目标点。
        ids = torch.randint(0, self.valid_targets.shape[2], size=(len(env_ids),), device=self.device)
        self.pos_command_w[env_ids] = self.valid_targets[
            self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids], ids
        ]

        # 在该 env 所属地形类型对应的范围里采样最大速度命令。
        r = torch.empty(len(env_ids), device=self.device)
        # x 方向线速度上限。
        self.max_command_b[env_ids, 0] = self.lin_vel_x_range[env_ids, 0] + r.uniform_(0.0, 1.0) * (
            self.lin_vel_x_range[env_ids, 1] - self.lin_vel_x_range[env_ids, 0]
        )
        # y 方向线速度上限。
        self.max_command_b[env_ids, 1] = self.lin_vel_y_range[env_ids, 0] + r.uniform_(0.0, 1.0) * (
            self.lin_vel_y_range[env_ids, 1] - self.lin_vel_y_range[env_ids, 0]
        )
        # z 轴角速度上限，也就是 yaw 方向转向速度。
        self.max_command_b[env_ids, 2] = self.ang_vel_z_range[env_ids, 0] + r.uniform_(0.0, 1.0) * (
            self.ang_vel_z_range[env_ids, 1] - self.ang_vel_z_range[env_ids, 0]
        )
        # 按概率采样“站立命令”，这类环境会把速度命令压成 0。
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

        # 只更新“本轮被重采样”且“属于随机速度地形”的 env。
        current_batch_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        current_batch_mask[env_ids] = True

        # 取交集：本批 env_ids 中需要随机速度覆盖的那些环境。
        update_mask = current_batch_mask & self.random_velocity_indices
        random_velocity_env_ids = update_mask.nonzero(as_tuple=False).flatten()

        if len(random_velocity_env_ids) > 0:
            # 分别采样随机 vx、vy、wz；这些值会在 _update_command 中覆盖正常速度命令。
            self.random_lin_vel_x[random_velocity_env_ids] = self.random_lin_vel_x_range[
                random_velocity_env_ids, 0
            ] + torch.rand(len(random_velocity_env_ids), device=self.device) * (
                self.random_lin_vel_x_range[random_velocity_env_ids, 1]
                - self.random_lin_vel_x_range[random_velocity_env_ids, 0]
            )
            self.random_lin_vel_y[random_velocity_env_ids] = self.random_lin_vel_y_range[
                random_velocity_env_ids, 0
            ] + torch.rand(len(random_velocity_env_ids), device=self.device) * (
                self.random_lin_vel_y_range[random_velocity_env_ids, 1]
                - self.random_lin_vel_y_range[random_velocity_env_ids, 0]
            )
            self.random_ang_vel_z[random_velocity_env_ids] = self.random_ang_vel_z_range[
                random_velocity_env_ids, 0
            ] + torch.rand(len(random_velocity_env_ids), device=self.device) * (
                self.random_ang_vel_z_range[random_velocity_env_ids, 1]
                - self.random_ang_vel_z_range[random_velocity_env_ids, 0]
            )
            # 小于 0.5 rad/s 的 yaw 随机命令直接置零，避免引入很弱但持续的转向噪声。
            self.random_ang_vel_z *= torch.abs(self.random_ang_vel_z) > 0.5

    def _update_command(self):
        """Re-target the position command to the current root state."""
        # 中文说明：内部辅助函数 `_update_command`，用于拆分 parkour 主流程中的局部计算步骤。
        # 世界系目标点减当前 root 世界位置，得到指向目标的向量。
        target_vec = self.pos_command_w - self.robot.data.root_pos_w[:, :3]
        # 只看水平面距离；z 方向不参与速度命令。
        target_dist = torch.norm(target_vec[:, :2], dim=1)
        # 用机器人 yaw 四元数把世界系目标向量转到 base 坐标系。
        self.pos_command_b[:] = quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w), target_vec)
        # 简单 P 控制：目标点越远，期望平面速度越大。
        self.vel_command_b[:, :2] = self.pos_command_b[:, :2] * self.cfg.velocity_control_stiffness

        # 让朝向目标指向目标点：根据世界系目标向量算目标 yaw。
        target_vec = self.pos_command_w - self.robot.data.root_pos_w
        target_direction = torch.atan2(target_vec[:, 1], target_vec[:, 0])

        # 计算最短角度误差，并 wrap 到 [-pi, pi]，避免 -pi/pi 边界跳变。
        self.heading_command_w = wrap_to_pi(target_direction - self.robot.data.heading_w)

        # yaw 角速度同样用 P 控制得到。
        self.vel_command_b[:, 2] = self.heading_command_w * self.cfg.heading_control_stiffness

        # 对线速度做限幅：如果某个轴超过限制，就整体缩放，尽量保持 vx/vy 的方向比例。
        vx = self.vel_command_b[:, 0]
        vy = self.vel_command_b[:, 1]
        # only_positive_lin_vel_x=True 时，不允许命令机器人倒退。
        min_x = (
            -self.max_command_b[:, 0]
            if not self.cfg.only_positive_lin_vel_x
            else torch.zeros_like(self.max_command_b[:, 0])
        )
        min_y = -self.max_command_b[:, 1]
        max_x = self.max_command_b[:, 0]
        max_y = self.max_command_b[:, 1]
        eps = 1e-6

        abs_vx = vx.abs()
        abs_vy = vy.abs()

        if not self.cfg.only_positive_lin_vel_x:
            # 先分别计算各轴独立限幅后的大小。
            clamped_vx = torch.clamp(abs_vx, min=min_x, max=max_x)
            clamped_vy = torch.clamp(abs_vy, min=min_y, max=max_y)

            # 根据主导轴决定整体缩放比例，这样速度方向不会被单轴 clamp 扭歪太多。
            scale_x = clamped_vx / (abs_vx + eps)
            scale_y = clamped_vy / (abs_vy + eps)
            scale = torch.where(abs_vx >= abs_vy, scale_x, scale_y)

            # 把缩放比例乘回原速度，符号自然保留。
            self.vel_command_b[:, 0] = vx * scale
            self.vel_command_b[:, 1] = vy * scale

        else:
            # 只允许前进时，直接对 x/y 分别限幅。
            self.vel_command_b[:, 0] = torch.clamp(vx, min=min_x, max=max_x)
            self.vel_command_b[:, 1] = torch.clamp(vy, min=min_y, max=max_y)

        # yaw 角速度按全局配置范围限幅。
        self.vel_command_b[:, 2] = torch.clamp(
            self.vel_command_b[:, 2],
            self.cfg.ranges.ang_vel_z[0],
            self.cfg.ranges.ang_vel_z[1],
        )
        # 如果已经接近目标点，就把所有速度命令清零，避免目标附近来回抖动。
        self.vel_command_b[:] *= (target_dist > self.cfg.target_dis_threshold).unsqueeze(-1)
        # 线速度太小时置零，减少非常小的无意义指令。
        self.vel_command_b[:, :2] *= (
            (torch.norm(self.vel_command_b[:, :2], dim=1) > self.cfg.lin_vel_threshold).float().unsqueeze(-1)
        )
        # yaw 角速度太小时置零，同样是为了避免细碎抖动。
        self.vel_command_b[:, 2] *= (torch.abs(self.vel_command_b[:, 2]) > self.cfg.ang_vel_threshold).float()
        # 本轮采样为 standing 的环境强制速度为 0。
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[standing_env_ids, :] = 0.0

        # 对指定随机速度地形，使用 _resample_command 中预采样的随机速度覆盖正常目标追踪速度。
        random_velocity_env_ids = self.random_velocity_indices.nonzero(as_tuple=False).flatten()
        self.vel_command_b[random_velocity_env_ids, 0] = self.random_lin_vel_x[random_velocity_env_ids]
        self.vel_command_b[random_velocity_env_ids, 1] = self.random_lin_vel_y[random_velocity_env_ids]
        self.vel_command_b[random_velocity_env_ids, 2] = self.random_ang_vel_z[random_velocity_env_ids]

    def _set_debug_vis_impl(self, debug_vis: bool):
        """内部辅助函数 `_set_debug_vis_impl`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # 第一次打开 debug 可视化时创建 marker；之后只切换可见性。
        if debug_vis:
            if not hasattr(self, "flat_patch_visualizer"):
                # flat_patch_visualizer 同时画当前目标点和所有候选 flat patch。
                self.cfg.flat_patch_visualizer_cfg.markers["Goal"].radius = self.cfg.target_dis_threshold
                self.cfg.flat_patch_visualizer_cfg.markers["Patches"].radius = self.cfg.target_dis_threshold
                self.flat_patch_visualizer = VisualizationMarkers(self.cfg.flat_patch_visualizer_cfg)
                # goal_vel_visualizer 画期望速度箭头。
                self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
                # current_vel_visualizer 画机器人当前实际速度箭头。
                self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)
            # 打开三个可视化对象。
            self.flat_patch_visualizer.set_visibility(True)
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        else:
            # 关闭时不销毁对象，只隐藏，避免频繁创建 marker。
            if hasattr(self, "flat_patch_visualizer"):
                self.flat_patch_visualizer.set_visibility(False)
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        """内部辅助函数 `_debug_vis_callback`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # 机器人还没初始化时不能读 root state，直接返回。
        if not self.robot.is_initialized:
            return
        if getattr(self.cfg, "patch_vis", True):
            # patch_vis=True 时，把所有候选 flat patch 和当前目标一起画出来。
            flat_patches = self.valid_targets.reshape(-1, 3)
            poses = torch.cat([self.pos_command_w, flat_patches], dim=0)
            marker_indices = torch.cat(
                [
                    torch.zeros(self.num_envs, dtype=torch.int, device=self.device),
                    torch.ones(flat_patches.shape[0], dtype=torch.int, device=self.device),
                ],
                dim=0,
            )
            self.flat_patch_visualizer.visualize(poses, marker_indices=marker_indices)
        else:
            # 否则只画当前目标点，场景更清爽。
            marker_indices = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
            self.flat_patch_visualizer.visualize(self.pos_command_w, marker_indices=marker_indices)
        # 速度箭头放在机器人 root 上方一点，避免和地面/机体重叠。
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        # 把 base-frame 的 xy 速度转换成世界系箭头朝向和长度。
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])
        # 分别显示期望速度和实际速度，方便看跟踪误差。
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""
        # 中文说明：内部辅助函数 `_resolve_xy_velocity_to_arrow`，用于拆分 parkour 主流程中的局部计算步骤。
        # 读取 marker 默认尺度，再按速度模长拉长箭头。
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 8.0
        # base-frame 中速度方向对应一个 yaw 角。
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        # 把箭头朝向从 base frame 转回 world frame，让可视化和场景坐标一致。
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

        return arrow_scale, arrow_quat
