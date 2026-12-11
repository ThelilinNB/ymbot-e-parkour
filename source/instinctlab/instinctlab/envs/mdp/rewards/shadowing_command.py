"""基于 shadowing command 的奖励函数。

这些奖励不直接读取 motion reference，而是读取 command manager 中已经生成好的
命令项。好处是：奖励与 policy 看到的命令保持完全一致，包括目标帧、
坐标系、mask 和 current_state_command 等处理。

通用计算模式：
1. 通过 ``env.command_manager.get_term(command_name)`` 取出命令项。
2. 用 ``command_utils`` 计算机器人当前状态与目标帧命令之间的误差。
3. 用 ``exp(-error^2 / std^2)`` 把误差转换为高斯型奖励。
4. 可选乘上命令项 mask，屏蔽参考数据中无效的关节/link。
5. 用 ``sum`` 或 ``prod`` 将逐通道奖励合并成每个环境一个标量。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

import instinctlab.envs.mdp.commands.utils as command_utils

if TYPE_CHECKING:
    from instinctlab.envs.mdp import (
        JointPosRefCommand,
        JointVelRefCommand,
        LinkPosRefCommand,
        LinkRotRefCommand,
        PositionRefCommand,
        RotationRefCommand,
    )


def track_joint_pos_shadowing_cmd_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std=0.5,
    masked: bool = True,
    combine_method: Literal["prod", "sum"] = "prod",
):
    """基于关节位置命令误差的指数型跟踪奖励。

    误差越小，奖励越接近 1；误差越大，奖励按高斯核衰减。

    Args:
        env: the environment
        asset_cfg: the configuration of the asset
        command_name: the name of the command to be used, e.g., "joint_pos_ref_command"
        masked: whether to use the reference data's joint position mask in computing distance
    """
    # 从 command manager 中取出关节位置参考命令。
    command_term: JointPosRefCommand = env.command_manager.get_term(command_name)
    if command_term is None:
        # 如果配置中没有该命令名，直接报错，避免静默返回错误奖励。
        raise ValueError(f"Command '{command_name}' not found in the environment.")

    # 计算当前关节位置 - 目标帧参考关节位置，形状为 (batch_size, num_joints)。
    joint_diff = command_utils.get_joint_pos_diff_to_cmd(
        env,
        asset_cfg=asset_cfg,
        command_term=command_term,
    )  # (batch_size, num_joints)
    # 只关心误差大小，不关心正负方向。
    joint_diff = torch.abs(joint_diff)  # (batch_size, num_joints)

    # 对每个关节单独计算高斯奖励：误差 0 -> 1，误差约 std -> exp(-1)。
    rewards = torch.exp(-torch.square(joint_diff) / (std * std))  # (batch_size, num_joints)
    # masked=True 时，只保留 motion reference 标记为有效的关节通道。
    rewards = (
        rewards * command_term.mask[command_term.ALL_INDICES, command_term.aiming_frame_idx] if masked else rewards
    )  # (batch_size, num_joints)

    if combine_method == "sum":
        # sum：把每个关节奖励相加，通道数越多总奖励可能越大。
        rewards = torch.sum(rewards, dim=-1)  # (batch_size,)
    elif combine_method == "prod":
        # prod：所有关节都要好，任一关节奖励很低都会拉低总奖励。
        rewards = torch.prod(rewards, dim=-1)

    return rewards


def track_joint_vel_shadowing_cmd_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std=0.5,
    masked: bool = True,
    combine_method: Literal["prod", "sum"] = "prod",
):
    """基于关节速度命令误差的指数型跟踪奖励。

    与关节位置版本完全类似，只是误差来自 ``joint_vel``。

    Args:
        env: the environment
        asset_cfg: the configuration of the asset
        command_name: the name of the command to be used, e.g., "joint_vel_ref_command"
        masked: whether to use the reference data's joint velocity mask in computing distance
    """
    # 取出关节速度参考命令。
    command_term: JointVelRefCommand = env.command_manager.get_term(command_name)
    if command_term is None:
        raise ValueError(f"Command '{command_name}' not found in the environment.")

    # 计算当前关节速度 - 目标帧参考关节速度。
    joint_diff = command_utils.get_joint_vel_diff_to_cmd(
        env,
        asset_cfg=asset_cfg,
        command_term=command_term,
    )  # (batch_size, num_joints)
    # 速度误差取绝对值，后续平方后正负本来也会消失。
    joint_diff = torch.abs(joint_diff)  # (batch_size, num_joints)

    # 每个关节速度通道单独计算高斯奖励。
    rewards = torch.exp(-torch.square(joint_diff) / (std * std))  # (batch_size, num_joints)
    # 可选应用速度命令 mask，忽略无效关节速度参考。
    rewards = (
        rewards * command_term.mask[command_term.ALL_INDICES, command_term.aiming_frame_idx] if masked else rewards
    )  # (batch_size, num_joints)

    if combine_method == "sum":
        # sum 合并适合“累计每个关节贡献”的奖励设计。
        rewards = torch.sum(rewards, dim=-1)  # (batch_size,)
    elif combine_method == "prod":
        # prod 合并更严格，鼓励所有关节速度同时接近参考。
        rewards = torch.prod(rewards, dim=-1)

    return rewards


def track_link_pos_shadowing_cmd_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std=0.3,
    masked: bool = True,
    combine_method: Literal["prod", "sum"] = "prod",
):
    """基于 link 位置命令误差的指数型跟踪奖励。

    对每个关注 link 先计算 3D 位置误差范数，再转为高斯奖励。

    Args:
        env: the environment
        asset_cfg: the configuration of the asset
        command_name: the name of the command to be used, e.g., "link_pos_ref_command"
        masked: whether to use the reference data's link position mask in computing distance
    """
    # 取出 link 位置参考命令。
    command_term: LinkPosRefCommand = env.command_manager.get_term(command_name)
    if command_term is None:
        raise ValueError(f"Command '{command_name}' not found in the environment.")

    # 计算当前 link 局部位置 - 目标帧参考 link 局部位置。
    link_diff = command_utils.get_link_pos_diff_to_cmd(
        env,
        asset_cfg=asset_cfg,
        command_term=command_term,
    )  # (batch_size, num_links, 3)
    # 位置误差先取绝对值；随后对 xyz 三维平方求和。
    link_diff = torch.abs(link_diff)  # (batch_size, num_links, 3)

    # 每个 link 得到一个高斯奖励，std 控制允许的位置误差尺度。
    rewards = torch.exp(-torch.sum(torch.square(link_diff), dim=-1) / (std * std))  # (batch_size, num_links)
    # 可选应用 link_pos mask，只跟踪参考中有效的 link。
    rewards = (
        rewards * command_term.mask[command_term.ALL_INDICES, command_term.aiming_frame_idx] if masked else rewards
    )  # (batch_size, num_links)

    if combine_method == "sum":
        # sum：每个 link 的奖励累加。
        rewards = torch.sum(rewards, dim=-1)  # (batch_size,)
    elif combine_method == "prod":
        # prod：任意 link 跟踪差都会明显降低总奖励。
        rewards = torch.prod(rewards, dim=-1)

    return rewards


def track_link_rot_shadowing_cmd_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std=0.3,
    masked: bool = True,
    combine_method: Literal["prod", "sum"] = "prod",
):
    """基于 link 旋转命令误差的指数型跟踪奖励。

    旋转误差由工具函数统一转换成角度大小，因此与命令内部 rotation_mode 无关。

    Args:
        env: the environment
        asset_cfg: the configuration of the asset
        command_name: the name of the command to be used, e.g., "link_rot_ref_command"
        masked: whether to use the reference data's link rotation mask in computing distance
    """
    # 取出 link 旋转参考命令。
    command_term: LinkRotRefCommand = env.command_manager.get_term(command_name)
    if command_term is None:
        raise ValueError(f"Command '{command_name}' not found in the environment.")

    # 计算当前 link 旋转到参考旋转的角度误差，形状为 (batch_size, num_links)。
    link_diff = command_utils.get_link_rot_diff_mag_to_cmd(
        env,
        asset_cfg=asset_cfg,
        command_term=command_term,
    )  # (batch_size, num_links)

    # 每个 link 的角度误差通过高斯核变成奖励。
    rewards = torch.exp(-torch.square(link_diff) / (std * std))  # (batch_size, num_links)
    # 可选应用 link_rot mask，忽略无效旋转参考。
    rewards = (
        rewards * command_term.mask[command_term.ALL_INDICES, command_term.aiming_frame_idx] if masked else rewards
    )  # (batch_size, num_links)

    if combine_method == "sum":
        # sum 合并时，各 link 贡献相加。
        rewards = torch.sum(rewards, dim=-1)  # (batch_size,)
    elif combine_method == "prod":
        # prod 合并时，所有 link 都需要旋转跟踪得好。
        rewards = torch.prod(rewards, dim=-1)

    return rewards
