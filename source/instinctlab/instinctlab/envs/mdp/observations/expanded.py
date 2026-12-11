"""
扩展观测函数模块（用于序列/循环模型）。

将标准的单步观测量扩展为多帧维度（在 dim=1 插入 num_frames），
以满足 LSTM、Transformer 等序列模型对历史帧输入的需要。
每个函数实际上是将当前帧数据复制 num_frames 次（广播）。
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.envs.mdp import base_ang_vel, joint_pos_rel, joint_vel, last_action, projected_gravity
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def expanded_base_ang_vel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    num_frames: int = 1,
) -> torch.Tensor:
    """The angular velocity of the base, but expanded in a new dimension (to meet the need of sequential models).
    Returns:
        (num_envs, num_frames, 3)
    """
    # 获取当前帧的基础角速度向量。
    ang_vel = base_ang_vel(env, asset_cfg)
    # 在时间维度上插入一个新的 frame 维度，并复制 num_frames 次，
    # 使其符合序列模型输入形状 (num_envs, num_frames, 3)。
    ang_vel = ang_vel.unsqueeze(1).expand(-1, num_frames, -1)
    return ang_vel


def expanded_projected_gravity(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    num_frames: int = 1,
) -> torch.Tensor:
    """The projected gravity, but expanded in a new dimension (to meet the need of sequential models).
    Returns:
        (num_envs, num_frames, 3)
    """
    # 获取当前帧的重力投影向量。
    gravity = projected_gravity(env, asset_cfg)
    # 将单帧观测扩展为多帧序列，便于 LSTM / Transformer 等模型使用。
    gravity = gravity.unsqueeze(1).expand(-1, num_frames, -1)
    return gravity


def expanded_joint_pos_rel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    num_frames: int = 1,
) -> torch.Tensor:
    """The relative joint positions, but expanded in a new dimension (to meet the need of sequential models).
    Returns:
        (num_envs, num_frames, num_joints)
    """
    # 获取当前时刻的相对关节位置。
    joint_pos_ = joint_pos_rel(env, asset_cfg)
    # 为关节状态增加历史帧维度，扩展为序列输入格式。
    joint_pos_ = joint_pos_.unsqueeze(1).expand(-1, num_frames, -1)
    return joint_pos_


def expanded_joint_vel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    num_frames: int = 1,
) -> torch.Tensor:
    """The joint velocities, but expanded in a new dimension (to meet the need of sequential models).
    Returns:
        (num_envs, num_frames, num_joints)
    """
    # 获取当前时刻的关节速度。
    vel = joint_vel(env, asset_cfg)
    # 将关节速度按时间维度复制，形成多帧观测。
    vel = vel.unsqueeze(1).expand(-1, num_frames, -1)
    return vel


def expanded_last_action(
    env: ManagerBasedEnv,
    action_name: str | None = None,
    num_frames: int = 1,
) -> torch.Tensor:
    """The last action taken, but expanded in a new dimension (to meet the need of sequential models).
    Returns:
        (num_envs, num_frames, num_actions)
    """
    # 获取上一时刻执行的动作。
    action = last_action(env, action_name)
    # 将动作状态扩展为多帧序列，方便策略模型使用历史动作信息。
    action = action.unsqueeze(1).expand(-1, num_frames, -1)
    return action
