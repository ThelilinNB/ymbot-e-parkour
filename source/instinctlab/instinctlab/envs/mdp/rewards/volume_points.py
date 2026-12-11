"""基于 VolumePoints 传感器的安全奖励/惩罚。

VolumePoints 会在机器人身体附近布置体积采样点，用这些点检测与虚拟障碍物或
环境的穿透情况。本文件的奖励主要用于 parkour/避障类任务：
- ``volume_points_penetration``：惩罚采样点穿透障碍并且仍有速度的情况。
- ``step_safety``：鼓励接触发生时没有明显穿透。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Sequence

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from instinctlab.sensors import VolumePoints

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def volume_points_penetration(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, tolerance: float = 0.0
) -> torch.Tensor:
    """惩罚 volume points 对环境/障碍物的穿透。

    直觉：如果一个采样点已经穿进障碍物，并且这个点还有速度，就说明机器人
    正在“往障碍里挤”，应该给惩罚。返回每个环境一个标量。
    """
    # 从 scene.sensors 中取出指定的 VolumePoints 传感器。
    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    # penetration_offset 是每个采样点的穿透向量，模长就是穿透深度。
    penetration = volume_sensor.data.penetration_offset  # (N, B_, P_, 3) where B_ and P_ varies in sensors
    # 把 body 维和 point 维展平，统一按“所有采样点”处理。
    penetration = penetration.flatten(1, 2)  # (N, B_*P_, 3)
    # 计算每个采样点的穿透深度。
    penetration_depth = torch.norm(penetration, dim=-1)  # (N, B_*P_)
    # tolerance 以下的小穿透视为可忽略；超过阈值的点才参与惩罚。
    in_obstacle = (penetration_depth > tolerance).float()  # (N, B_*P_)
    # 读取每个采样点的世界系速度。
    points_vel = volume_sensor.data.points_vel_w  # (N, B_, P_, 3) where B_ and P_ varies in sensors
    # 同样展平为所有采样点。
    points_vel = points_vel.flatten(1, 2)  # (N, B_*P_, 3)
    # 速度大小用于衡量穿透点的运动强度。
    points_vel_norm = torch.norm(points_vel, dim=-1)  # (N, B_*P_)
    # 惩罚 = 是否穿透 * 速度大小 * 穿透深度；1e-6 避免速度为 0 时梯度/数值完全消失。
    velocity_times_penetration = in_obstacle * (points_vel_norm + 1e-6) * penetration_depth  # (N, B_*P_)

    # 对每个环境的所有采样点求和，得到 batch reward/penalty。
    return torch.sum(velocity_times_penetration, dim=-1)


def step_safety(
    env: ManagerBasedRLEnv,
    volume_points_cfg: SceneEntityCfg,
    contact_forces_cfg: SceneEntityCfg,
    epsilon: float = 1e-5,
    once: bool = False,
) -> torch.Tensor:
    """接触安全奖励：鼓励接触时没有明显穿透。

    使用 ``-log(penetration + epsilon)``：穿透越小奖励越大；只在发生接触的
    body 上计入。注意这个函数名叫 reward，但实际符号取决于配置中的 weight。

    Inspired by Deep Tracking Control and Robot Parkour Learning and Humanoid Parkour Learning.
    NOTE: make sure the contact forces sensor is selected for that the volume points sensors are interested in.
    aka. The number of selected bodies in the contact forces sensor should be the same as the number of selected bodies
    in all volume points sensors.
    NOTE: Be aware of the body order.
    """
    # 取出体积点传感器，用于读取穿透深度。
    volume_sensor: VolumePoints = env.scene.sensors[volume_points_cfg.name]
    # 取出接触传感器，用于判断哪些 body 当前/最近发生接触。
    contact_sensor: ContactSensor = env.scene.sensors[contact_forces_cfg.name]
    # 每个体积点的穿透向量，形状为 (环境数, body数, point数, xyz)。
    penetration = volume_sensor.data.penetration_offset  # (N, B_, P_, 3) where B_ and P_ varies in sensors
    # 每个点的穿透深度。
    penetration_depth = torch.norm(penetration, dim=-1)  # (N, B_, P_)
    # 对每个 body 取所有点中的最大穿透，代表该 body 的最严重穿透程度。
    penetration_depth_max = torch.max(penetration_depth, dim=-1)[0]  # (N, B_)
    if once:
        # once=True 时，只在首次接触的那一帧计入奖励。
        contacts = contact_sensor.compute_first_contact(env.step_dt)[:, contact_forces_cfg.body_ids]  # (N, B_)
    else:
        # once=False 时，查看力传感器历史窗口；只要窗口内接触力超过阈值，就认为有接触。
        contact_forces = contact_sensor.data.net_forces_w_history[:, :, contact_forces_cfg.body_ids, :]  # (N, T, B_, 3)
        contacts = torch.norm(contact_forces, dim=-1).max(dim=1)[0] > 1.0  # (N, B_)

    # 穿透越小，-log 越大；只对接触 body 生效。
    rewards = -torch.log(penetration_depth_max + epsilon) * contacts
    # 对每个环境的所有 body 求和。
    return torch.sum(rewards, dim=-1)
