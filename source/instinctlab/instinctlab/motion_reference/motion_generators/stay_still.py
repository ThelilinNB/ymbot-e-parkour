from __future__ import annotations

import inspect
import os
import yaml
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

from instinctlab.motion_reference import MotionReferenceData, MotionReferenceState
from instinctlab.motion_reference.motion_buffer import MotionBuffer

if TYPE_CHECKING:
    from .stay_still_cfg import StayStillMotionCfg

import numpy as np
import torch


class StayStillMotion(MotionBuffer):
    """生成“保持静止”的 motion reference。

    这个 buffer 不读取文件，而是在运行初期记录机器人当前姿态作为 rest pose，
    之后把该 rest pose 重复填充到未来参考帧中。
    """

    cfg: StayStillMotionCfg

    # 标记为生成式 motion buffer：轨迹不是从离线文件读取的。
    generative: bool = True

    def __init__(
        self,
        cfg: StayStillMotionCfg,
        *args,
        **kwargs,
    ):
        # 初始化 MotionBuffer 基类。
        super().__init__(cfg, *args, **kwargs)

        # 每个环境记录一份静止关节姿态，形状 (num_envs, num_joints)。
        self.rest_joint_pos = torch.zeros_like(self.articulation_view.get_dof_positions())
        # 每个环境记录一份静止 base pose，格式 [pos(3), quat(4)]。
        self.rest_base_pose = torch.zeros(self.rest_joint_pos.shape[0], 7, device=self.device)

    @property
    def num_trajectories(self) -> int:
        """返回伪轨迹数量，用于 manager 按比例分配 env。"""
        return self.cfg.pseudo_num_trajectories

    def reset(self, env_ids: Sequence[int] | torch.Tensor, symmetric_augmentation_mask_buffer: torch.Tensor) -> None:
        """静止生成器 reset 时不需要重新采样 motion。"""
        pass

    def fill_init_reference_state(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        env_origins: torch.Tensor,
        state_buffer: MotionReferenceState,
    ) -> None:
        """填充 reset 时机器人应处于的静止初始状态。"""

        # 使用记录的静止关节位置作为初始关节位置。
        state_buffer.joint_pos[env_ids] = self.rest_joint_pos[env_ids]
        # 静止任务初始关节速度为 0。
        state_buffer.joint_vel[env_ids] = 0.0
        # base 初始位置使用环境原点。
        state_buffer.base_pos_w[env_ids] = env_origins[env_ids]
        # 额外抬高 base，避免 spawn 时穿地。
        state_buffer.base_pos_w[env_ids, 2] += self.cfg.resting_pose_spawn_height_offset
        # 初始姿态为单位四元数。
        state_buffer.base_quat_w[env_ids] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).expand(
            len(env_ids), -1
        )
        # base 初始线速度/角速度均为 0。
        state_buffer.base_lin_vel_w[env_ids] = 0.0
        state_buffer.base_ang_vel_w[env_ids] = 0.0

    def fill_motion_data(
        self,
        env_ids: torch.Tensor,
        sample_timestamp: torch.Tensor,
        env_origins: torch.Tensor,
        data_buffer: MotionReferenceData,
    ) -> None:
        """用静止参考填充 MotionReferenceData。"""

        # 读取当前机器人关节位置，用于记录 rest pose 或作为早期参考。
        joint_pos = self.articulation_view.get_dof_positions().clone()  # (num_envs, num_dofs)
        joint_pos = joint_pos[env_ids]

        # 读取当前机器人 root pose；PhysX 四元数通常为 xyzw。
        base_pose_w = self.articulation_view.get_root_transforms().clone()[:, :7]  # in case of changing API.
        _base_pos_w = base_pose_w[env_ids][:, :3]
        # 转换为项目统一 wxyz 四元数。
        _base_quat_w = math_utils.convert_quat(base_pose_w[env_ids][:, 3:7], to="wxyz")
        base_pose_w = torch.cat((_base_pos_w, _base_quat_w), dim=-1)

        # 判断当前采样时间是否处于“记录 rest pose”的时间点/时间窗口内。
        if isinstance(self.cfg.mark_base_rest_pose_time, (list, tuple)):
            store_sample_pose_mask = (
                sample_timestamp[:, 0] > self.cfg.mark_base_rest_pose_time[0]
                and sample_timestamp[:, 0] < self.cfg.mark_base_rest_pose_time[1]
            )
        else:
            store_sample_pose_mask = sample_timestamp[:, 0] < self.cfg.mark_base_rest_pose_time
        # 对满足条件的 env，把当前关节和 base pose 保存为 rest pose。
        self.rest_joint_pos[env_ids[store_sample_pose_mask]] = joint_pos[store_sample_pose_mask]
        self.rest_base_pose[env_ids[store_sample_pose_mask]] = base_pose_w[store_sample_pose_mask]

        # 判断当前是否已经过了记录窗口；过了以后使用保存的 rest pose 作为参考。
        if isinstance(self.cfg.mark_base_rest_pose_time, (list, tuple)):
            use_rest_pose_mask = sample_timestamp[:, 0] > self.cfg.mark_base_rest_pose_time[1]
        else:
            use_rest_pose_mask = sample_timestamp[:, 0] > self.cfg.mark_base_rest_pose_time
        # 将需要静止参考的 env 替换为已记录 rest pose。
        joint_pos[use_rest_pose_mask] = self.rest_joint_pos[env_ids[use_rest_pose_mask]]
        base_pose_w[use_rest_pose_mask] = self.rest_base_pose[env_ids[use_rest_pose_mask]]

        # 拆分 base 位置和四元数。
        base_pos_w, base_quat_w = base_pose_w[:, :3], base_pose_w[:, 3:7]

        # 用 FK 根据静止关节姿态计算关注 link 的 base 系位姿。
        # 对完全静止任务，这些也可近似替换成常量/全零，但 FK 更准确。
        link_pos_quat_b = self.forward_kinematics_func(joint_pos)
        link_pos_b = link_pos_quat_b[..., :3]
        link_quat_b = link_pos_quat_b[..., 3:]
        # 将 link base 系位姿组合到世界系。
        link_pos_w, link_quat_w = math_utils.combine_frame_transforms(
            base_pos_w.unsqueeze(1).expand(-1, link_pos_b.shape[1], -1),
            base_quat_w.unsqueeze(1).expand(-1, link_pos_b.shape[1], -1),
            link_pos_b,
            link_quat_b,
        )

        # 参考窗口的帧数。
        n_frames = data_buffer.joint_pos.shape[1]
        # 将同一个静止关节姿态复制到所有未来参考帧。
        data_buffer.joint_pos[env_ids] = joint_pos.unsqueeze(1).expand(-1, n_frames, -1)
        # 静止参考速度为 0。
        data_buffer.joint_vel[env_ids] = 0.0
        # 生成式静止参考始终有效。
        data_buffer.validity[env_ids] = 1.0
        # base 和 link 位姿也复制到所有未来帧。
        data_buffer.base_pos_w[env_ids] = base_pos_w.unsqueeze(1).expand(-1, n_frames, -1)
        data_buffer.base_quat_w[env_ids] = base_quat_w.unsqueeze(1).expand(-1, n_frames, -1)
        data_buffer.link_pos_b[env_ids] = link_pos_b.unsqueeze(1).expand(-1, n_frames, -1, -1)
        data_buffer.link_quat_b[env_ids] = link_quat_b.unsqueeze(1).expand(-1, n_frames, -1, -1)
        data_buffer.link_pos_w[env_ids] = link_pos_w.unsqueeze(1).expand(-1, n_frames, -1, -1)
        data_buffer.link_quat_w[env_ids] = link_quat_w.unsqueeze(1).expand(-1, n_frames, -1, -1)
