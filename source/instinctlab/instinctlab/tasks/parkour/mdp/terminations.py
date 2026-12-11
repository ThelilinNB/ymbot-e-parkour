"""Parkour 任务配置与 MDP 组件模块，组织越障任务的环境、奖励、终止和训练配置。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def sub_terrain_out_of_bounds(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), distance_buffer: float = 3.0
) -> torch.Tensor:
    """Terminate when the actor move too close to the edge of the sub terrain.

    If the actor moves too close to the edge of the sub terrain, the termination is activated. The distance
    to the edge of the sub terrain is calculated based on the size of the sub terrain and the distance buffer.
    """
    # 中文说明：判断机器人是否离开当前子地形边界。
    if env.scene.cfg.terrain.terrain_type == "plane":
        return False  # we have infinite terrain because it is a plane
    elif env.scene.cfg.terrain.terrain_type == "generator":
        # obtain the size of the sub-terrains
        terrain_gen_cfg = env.scene.terrain.cfg.terrain_generator
        grid_width, grid_length = terrain_gen_cfg.size
        # extract the used quantities (to enable type-hinting)
        asset: RigidObject = env.scene[asset_cfg.name]

        # check if the agent is out of bounds
        x_out_of_bounds = (
            torch.abs(asset.data.root_pos_w[:, 0] - env.scene.terrain.env_origins[:, 0])
            > 0.5 * grid_width - distance_buffer
        )
        y_out_of_bounds = (
            torch.abs(asset.data.root_pos_w[:, 1] - env.scene.terrain.env_origins[:, 1])
            > 0.5 * grid_length - distance_buffer
        )
        return torch.logical_or(x_out_of_bounds, y_out_of_bounds)
    else:
        raise ValueError("Received unsupported terrain type, must be either 'plane' or 'generator'.")


def root_height_below_env_origin_minimum(
    env: ManagerBasedRLEnv, minimum_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Terminate when the asset's root height is below the minimum height."""
    # 中文说明：判断机器人 root 高度是否低于环境原点下方阈值。
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    terrain_base_height = torch.clamp(env.scene.env_origins[:, 2], max=0.0)
    return asset.data.root_pos_w[:, 2] - terrain_base_height < minimum_height


def unstable_robot_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_abs_joint_pos: float = 10.0,
    max_abs_joint_vel: float = 100.0,
    max_abs_root_vel: float = 50.0,
) -> torch.Tensor:
    """Terminate numerically invalid or physically exploded simulation states."""
    # 中文说明：检测机器人状态张量是否出现 NaN/Inf 等不稳定数值。
    asset = env.scene[asset_cfg.name]
    root_state = asset.data.root_state_w
    joint_pos = asset.data.joint_pos
    joint_vel = asset.data.joint_vel

    non_finite = (
        ~torch.isfinite(root_state).all(dim=1)
        | ~torch.isfinite(joint_pos).all(dim=1)
        | ~torch.isfinite(joint_vel).all(dim=1)
    )
    excessive = (
        (torch.abs(joint_pos) > max_abs_joint_pos).any(dim=1)
        | (torch.abs(joint_vel) > max_abs_joint_vel).any(dim=1)
        | (torch.abs(root_state[:, 7:13]) > max_abs_root_vel).any(dim=1)
    )
    return non_finite | excessive
