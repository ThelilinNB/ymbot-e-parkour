"""Parkour 任务配置与 MDP 组件模块，组织越障任务的环境、奖励、终止和训练配置。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def modify_reward_weight_deferred(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    weight: float,
    num_steps: int,
) -> float:
    """Change a reward weight after the custom reward manager is installed.

    InstinctLab temporarily installs Isaac Lab's empty ``RewardManager`` while
    loading the parent environment, and replaces it with ``MultiRewardManager``
    afterwards. Isaac Lab's ``modify_reward_weight`` resolves its target term
    during curriculum construction, which is too early for this environment.
    Resolve it on the first curriculum update instead.
    """
    del env_ids  # the reward weight is global, not per-environment
    term_cfg = env.reward_manager.get_term_cfg(term_name)
    if env.common_step_counter > num_steps and term_cfg.weight != weight:
        term_cfg.weight = weight
        env.reward_manager.set_term_cfg(term_name, term_cfg)
    return float(term_cfg.weight)


def tracking_exp_vel(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_vel_threshold: tuple = (0.3, 0.6),
    ang_vel_threshold: tuple = (0.3, 0.5),
    min_episode_fraction_for_move_up: float | None = None,
    max_episode_fraction_for_move_down: float | None = None,
    min_forward_progress_ratio_for_move_up: float | None = None,
) -> torch.Tensor:
    """Curriculum based on the velocity tracking performance (exponential score) of the robot.

    This term is used to increase the difficulty of the terrain when the robot tracks its commanded velocity well
    (high score). It decreases the difficulty when the robot tracks its commanded velocity poorly (low score).

    Args:
        env: The learning environment.
        env_ids: The environment ids for which the curriculum should be computed.
        asset_cfg: The configuration of the robot articulation in the scene.
        lin_vel_threshold: A tuple specifying the lower and upper threshold for the linear velocity tracking
            score (exponential kernel).
            If the score is below the lower threshold (poor tracking), the terrain difficulty is decreased.
            If the score is above the upper threshold (good tracking), the terrain difficulty is increased.
        ang_vel_threshold: A tuple specifying the lower and upper threshold for the angular velocity tracking
            score (exponential kernel).
            Similar logic applies as lin_vel_threshold.
        min_episode_fraction_for_move_up: Optional minimum completed episode
            fraction required before an environment can move to harder terrain.
        max_episode_fraction_for_move_down: Optional episode fraction below
            which an environment is moved down, even if its brief velocity
            tracking score was acceptable.
        min_forward_progress_ratio_for_move_up: Optional minimum ratio between
            episode-integrated positive actual and commanded forward velocity.
            This prevents a stationary survivor from advancing on low-speed
            terrain commands merely because its exponential tracking score is
            still moderately high.
    Returns:
        The mean terrain level for the given environment ids.
    """
    # 中文说明：根据速度跟踪表现调整地形课程难度。
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_term("base_velocity")
    tracking_exp_vel_xy = command.metrics["tracking_exp_vel_xy"][env_ids]
    tracking_exp_vel_yaw = command.metrics["tracking_exp_vel_yaw"][env_ids]
    move_up = (tracking_exp_vel_xy > lin_vel_threshold[1]) & (
        tracking_exp_vel_yaw > ang_vel_threshold[1]
    )
    move_down = tracking_exp_vel_xy < lin_vel_threshold[0]
    if min_forward_progress_ratio_for_move_up is not None:
        min_progress_ratio = float(min_forward_progress_ratio_for_move_up)
        if not 0.0 <= min_progress_ratio <= 1.0:
            raise ValueError("min_forward_progress_ratio_for_move_up must be in [0, 1]")
        command_forward = command.metrics["command_forward_vel"][env_ids]
        actual_forward = command.metrics["actual_forward_vel"][env_ids]
        progress_ratio = actual_forward / command_forward.clamp_min(1.0e-6)
        # A zero forward command is not evidence that a locomotion terrain was
        # solved, so it must not promote the environment.
        move_up &= (command_forward > 1.0e-6) & (progress_ratio >= min_progress_ratio)
    if min_episode_fraction_for_move_up is not None or max_episode_fraction_for_move_down is not None:
        move_up_fraction = (
            0.0
            if min_episode_fraction_for_move_up is None
            else float(min_episode_fraction_for_move_up)
        )
        move_down_fraction = (
            0.0
            if max_episode_fraction_for_move_down is None
            else float(max_episode_fraction_for_move_down)
        )
        if not 0.0 <= move_down_fraction <= move_up_fraction <= 1.0:
            raise ValueError(
                "terrain survival fractions must satisfy "
                "0 <= max_episode_fraction_for_move_down <= "
                "min_episode_fraction_for_move_up <= 1"
            )
        episode_steps = env.episode_length_buf[env_ids]
        completed_episode = episode_steps > 0
        episode_fraction = episode_steps.float() / max(float(env.max_episode_length), 1.0)
        if min_episode_fraction_for_move_up is not None:
            move_up &= completed_episode & (episode_fraction >= move_up_fraction)
        if max_episode_fraction_for_move_down is not None:
            move_down |= completed_episode & (episode_fraction < move_down_fraction)
    move_down &= ~move_up
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())
