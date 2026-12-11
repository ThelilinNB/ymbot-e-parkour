"""跟踪命令相关的辅助计算函数。

这些函数通常被奖励项、观测项或日志项调用，用来比较机器人当前状态和
shadowing command 中目标帧的参考状态。返回值保持批量维度，便于直接
在 ManagerBasedRLEnv 的向量化环境中使用。
"""

from __future__ import annotations

import numpy as np
import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

import instinctlab.utils.math as instinct_math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject

    from instinctlab.envs.mdp import (
        JointPosRefCommand,
        JointVelRefCommand,
        LinkPosRefCommand,
        LinkRotRefCommand,
        PositionRefCommand,
        RotationRefCommand,
        ShadowingCommandBase,
    )


def get_joint_pos_diff_to_cmd(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_term: JointPosRefCommand,
) -> torch.Tensor:
    """计算当前关节位置与参考命令之间的差值。

    差值定义为 ``当前关节位置 - 目标帧参考关节位置``，形状为
    ``(num_envs, num_joints)``。常用于 tracking reward 或误差日志。

    Args:
        env: the environment
        asset_cfg: the configuration of the asset
        command_name: the name of the command to be used, e.g., "joint_pos_ref_command"
    """
    # 从场景中取出机器人 articulation，后续读取实时关节状态。
    asset: Articulation = env.scene[asset_cfg.name]

    # obtain the joint position of the robot
    joint_pos = asset.data.joint_pos
    # aiming_frame_idx 指向当前应该跟踪的参考帧；ALL_INDICES 用于批量索引所有环境。
    ref_joint_pos = command_term.command[command_term.ALL_INDICES, command_term.aiming_frame_idx]

    joint_diff = joint_pos - ref_joint_pos  # (batch_size, num_joints)

    return joint_diff  # (batch_size, num_joints)


def get_joint_vel_diff_to_cmd(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_term: JointVelRefCommand,
) -> torch.Tensor:
    """计算当前关节速度与参考命令之间的差值。

    差值定义为 ``当前关节速度 - 目标帧参考关节速度``，形状为
    ``(num_envs, num_joints)``。

    Args:
        env: the environment
        asset_cfg: the configuration of the asset
        command_name: the name of the command to be used, e.g., "joint_vel_ref_command"
    """
    # 从场景中取出机器人 articulation，后续读取实时关节速度。
    asset: Articulation = env.scene[asset_cfg.name]

    # obtain the joint velocity of the robot
    joint_vel = asset.data.joint_vel
    # 只比较目标帧，不展开整段未来参考序列。
    ref_joint_vel = command_term.command[command_term.ALL_INDICES, command_term.aiming_frame_idx]

    joint_diff = joint_vel - ref_joint_vel  # (batch_size, num_joints)

    return joint_diff  # (batch_size, num_joints)


def get_link_pos_diff_to_cmd(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_term: LinkPosRefCommand,
) -> torch.Tensor:
    """计算机器人各关注 link 的局部位置误差。

    当前位置先从世界坐标系转换到机器人根节点坐标系，再与命令中的局部
    link 位置参考相减。返回形状为 ``(num_envs, num_links, 3)``。

    ## NOTE
        Currently, we consider the LinkPosRefCommand only specify local link positions.
    Args:
        env: the environment
        asset_cfg: the configuration of the asset
        command_name: the name of the command to be used, e.g., "link_pos_ref_command"
    """
    # 根据 motion reference 中配置的 link 名称查找刚体索引，保持顺序一致。
    asset: RigidObject = env.scene[asset_cfg.name]
    links = asset.find_bodies(command_term.link_of_interests, preserve_order=True)
    link_indices = links[0]

    # 将 link 世界坐标转换到 root/base 局部坐标系，和命令定义的坐标系对齐。
    link_pos_w = asset.data.body_pos_w[:, link_indices]  # (batch_size, num_links, 3)
    root_pos_w = asset.data.root_pos_w
    root_quat_w = asset.data.root_quat_w
    root_pos_w_inv, root_quat_w_inv = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w)
    link_pos = math_utils.transform_points(
        link_pos_w,
        root_pos_w_inv,
        root_quat_w_inv,
    )
    # 读取目标帧的参考 link 位置。
    ref_link_pos = command_term.command[command_term.ALL_INDICES, command_term.aiming_frame_idx]

    link_diff = link_pos - ref_link_pos  # (batch_size, num_links, 3)

    return link_diff  # (batch_size, num_links, 3)


def get_link_rot_diff_mag_to_cmd(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_term: LinkRotRefCommand,
) -> torch.Tensor:
    """计算机器人各关注 link 与参考旋转之间的角度误差大小。

    命令中的旋转可能用四元数、轴角、欧拉角或 tan-norm 表示，这里会统一
    转为四元数后调用 ``quat_error_magnitude``。返回形状为
    ``(num_envs, num_links)``。

    Args:
        env: the environment
        asset_cfg: the configuration of the asset
        command_name: the name of the command to be used, e.g., "link_rot_ref_command"
    """
    # 按关注 link 名称查找对应的 body 索引。
    asset: RigidObject = env.scene[asset_cfg.name]
    links = asset.find_bodies(command_term.link_of_interests, preserve_order=True)
    link_indices = links[0]

    # obtain the link rotation of the robot
    link_rot = asset.data.body_quat_w  # (batch_size, num_all_links, 4)
    link_rot = link_rot[:, link_indices, :]  # (batch_size, num_links, 4)
    # 根据配置的旋转编码方式，把参考旋转统一恢复为四元数。
    ref_link_rot = command_term.command[command_term.ALL_INDICES, command_term.aiming_frame_idx]
    if command_term.cfg.rotation_mode == "euler":
        # convert the reference link rotation from euler angles to quaternion
        ref_link_rot = math_utils.quat_from_euler_xyz(
            ref_link_rot[..., 0],  # roll
            ref_link_rot[..., 1],  # pitch
            ref_link_rot[..., 2],  # yaw
        )
    elif command_term.cfg.rotation_mode == "axis_angle":
        # convert the reference link rotation from axis-angle to quaternion
        ref_link_rot = math_utils.quat_from_angle_axis(
            torch.norm(ref_link_rot, dim=-1),  # angle
            ref_link_rot,
        )
    elif command_term.cfg.rotation_mode == "tannorm":
        ref_link_rot = instinct_math_utils.tan_norm_to_quat(ref_link_rot)
    elif command_term.cfg.rotation_mode == "quaternion":
        pass
    else:
        raise ValueError(f"Unsupported rotation mode: {command_term.cfg.rotation_mode}")

    # compute the difference in quaternion representation
    link_diff = math_utils.quat_error_magnitude(link_rot, ref_link_rot)  # (batch_size, num_links)

    return link_diff  # (batch_size, num_links)


def matching_command_timing(
    buffer: torch.Tensor,
    shadowing_command: ShadowingCommandBase,
    check_at_keyframe_threshold: float,
) -> torch.Tensor:
    """按目标帧时序过滤 reward/metric buffer。

    当 ``check_at_keyframe_threshold`` 非负时，只在距离目标帧足够近的时刻
    保留 buffer；当目标帧索引为 -1 时说明参考已结束或无效，直接屏蔽。
    """
    if check_at_keyframe_threshold >= 0:
        # 只在接近 keyframe 的时间窗口内给非零奖励/统计值。
        buffer = buffer * (shadowing_command.time_to_aiming_frame <= check_at_keyframe_threshold).float()

    # aiming_frame_idx < 0 表示当前没有有效目标帧，需要屏蔽该项。
    buffer = buffer * (shadowing_command.aiming_frame_idx >= 0)

    return buffer
