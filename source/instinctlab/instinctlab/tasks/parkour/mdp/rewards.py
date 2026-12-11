"""Parkour 任务配置与 MDP 组件模块，组织越障任务的环境、奖励、终止和训练配置。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _moving_command(env: ManagerBasedRLEnv, command_name: str, vel_threshold: float) -> torch.Tensor:
    """内部辅助函数 `_moving_command`，用于拆分 parkour 主流程中的局部计算步骤。"""
    # 读取命令管理器里名为 command_name 的速度命令，通常是 [vx, vy, yaw_rate]。
    command = env.command_manager.get_command(command_name)
    # 只要平面速度或 yaw 速度超过阈值，就认为当前环境处于“需要移动”的状态。
    return torch.logical_or(torch.norm(command[:, :2], dim=1) > vel_threshold, torch.abs(command[:, 2]) > vel_threshold)


def action_bounds_l2(
    env: ManagerBasedRLEnv,
    action_indices: list[int],
    lower_bound: float,
    upper_bound: float,
    linear_threshold: float | None = None,
) -> torch.Tensor:
    """Penalize raw policy actions outside a per-joint safe interval.

    ``ActionManager.action`` is intentionally used instead of the processed
    joint target.  The latter may already be clipped and would hide a saturated
    actor from PPO.  With ``linear_threshold``, the loss is quadratic near the
    boundary and linear for large violations.  This avoids a numerical square
    explosion without making the reward constant for a badly saturated actor.
    """
    if lower_bound >= upper_bound:
        raise ValueError(f"lower_bound ({lower_bound}) must be smaller than upper_bound ({upper_bound})")
    if linear_threshold is not None and linear_threshold <= 0.0:
        raise ValueError(f"linear_threshold must be positive, got {linear_threshold}")

    actions = env.action_manager.action[:, action_indices]
    lower_excess = torch.clamp(lower_bound - actions, min=0.0)
    upper_excess = torch.clamp(actions - upper_bound, min=0.0)
    excess = lower_excess + upper_excess
    if linear_threshold is None:
        loss = torch.square(excess)
    else:
        loss = torch.where(
            excess <= linear_threshold,
            torch.square(excess),
            2.0 * linear_threshold * excess - linear_threshold**2,
        )
    return torch.sum(loss, dim=1)


def joint_pos_manual_limit_proximity_l2(
    env: ManagerBasedRLEnv,
    bounds: tuple[float, float],
    activation_margin: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joints smoothly as they approach a configured safety limit.

    Unlike Isaac Lab's generic ``joint_pos_limits`` reward, this term uses the
    same manual bounds as the corresponding episode termination.  The penalty
    is zero outside the activation band, reaches one at the boundary, and keeps
    growing quadratically after a violation.  This gives SAC a dense warning
    before a safety termination instead of relying on a sparse terminal bit.
    """
    lower, upper = bounds
    if lower >= upper:
        raise ValueError(f"lower bound ({lower}) must be smaller than upper bound ({upper})")
    if activation_margin <= 0.0:
        raise ValueError(f"activation_margin must be positive, got {activation_margin}")
    if 2.0 * activation_margin >= upper - lower:
        raise ValueError(
            "activation_margin must be smaller than half of the safety interval: "
            f"margin={activation_margin}, bounds={bounds}"
        )

    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    distance_to_lower = joint_pos - lower
    distance_to_upper = upper - joint_pos
    distance_to_nearest_limit = torch.minimum(distance_to_lower, distance_to_upper)
    normalized_proximity = torch.clamp(
        (activation_margin - distance_to_nearest_limit) / activation_margin,
        min=0.0,
    )
    return torch.sum(torch.square(normalized_proximity), dim=1)


def joint_deviation_when_standing_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    vel_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize selected joints moving away from their default pose at zero command.

    Unlike :func:`stand_still`, this term honors ``asset_cfg.joint_ids`` and
    has no dead-zone offset.  It is therefore suitable for keeping both ankle
    roll joints centered at exactly zero while stationary without restricting
    the ankle motion needed for commanded walking and stair traversal.
    """
    asset = env.scene[asset_cfg.name]
    joint_deviation = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    is_standing = torch.logical_not(_moving_command(env, command_name, vel_threshold))
    return torch.sum(torch.square(joint_deviation), dim=1) * is_standing


def selected_action_l2_when_standing(
    env: ManagerBasedRLEnv,
    action_indices: list[int],
    command_name: str,
    vel_threshold: float,
) -> torch.Tensor:
    """Penalize selected raw policy actions only while the command is stationary.

    This complements a joint-position centering term: it acts on the policy
    output before the actuator has time to move, preventing the first RL action
    from immediately replacing a zero-angle fixed-stand target with a biased
    ankle target.  Moving commands disable the term so the selected joints
    remain available for balance and terrain traversal.
    """
    actions = env.action_manager.action[:, action_indices]
    is_standing = torch.logical_not(_moving_command(env, command_name, vel_threshold))
    return torch.sum(torch.square(actions), dim=1) * is_standing


def _finite_camera_ray_hits(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    """内部辅助函数 `_finite_camera_ray_hits`，用于拆分 parkour 主流程中的局部计算步骤。"""
    # 从 scene 里安全获取相机/RayCaster 传感器；不存在时返回一组 None，调用方走 fallback。
    sensor = env.scene.sensors.get(sensor_cfg.name, None)
    if sensor is None:
        return None, None, None, None
    # 不同传感器可能把 ray_hits_w 暴露在 sensor 上，也可能放在 sensor.data 上。
    ray_hits = getattr(sensor, "ray_hits_w", None)
    if ray_hits is None and hasattr(sensor, "data"):
        ray_hits = getattr(sensor.data, "ray_hits_w", None)
    if ray_hits is None:
        return None, None, None, None
    # 展平成 [num_envs, num_rays, 3]，方便统一计算前向/横向距离。
    ray_hits = ray_hits.reshape(ray_hits.shape[0], -1, 3)
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w
    if ray_hits.shape[0] != root_pos.shape[0]:
        return None, None, None, None
    # 用机器人当前 heading 构造世界系下的前向/左向单位向量。
    heading_w = asset.data.heading_w
    forward_w = torch.stack([torch.cos(heading_w), torch.sin(heading_w)], dim=1)
    left_w = torch.stack([-torch.sin(heading_w), torch.cos(heading_w)], dim=1)
    # ray 命中点相对 root 的水平位移。
    rel_xy = ray_hits[..., :2] - root_pos[:, None, :2]
    # 投影到机器人前向和横向坐标，后续可以筛选“机器人前方、身体宽度附近”的地形点。
    forward_dist = torch.sum(rel_xy * forward_w[:, None, :], dim=-1)
    lateral_dist = torch.sum(rel_xy * left_w[:, None, :], dim=-1)
    # 有效命中点必须 xyz 都是有限值。
    finite = torch.isfinite(ray_hits).all(dim=-1)
    return ray_hits, forward_dist, lateral_dist, finite


def _foot_scanner_terrain_rise(
    env: ManagerBasedRLEnv,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    foot_asset_cfg: SceneEntityCfg,
    min_rise: float,
    max_rise: float,
) -> torch.Tensor:
    """内部辅助函数 `_foot_scanner_terrain_rise`，用于拆分 parkour 主流程中的局部计算步骤。"""
    # 取左右脚中更低的脚高度作为当前脚底参考高度。
    foot_asset = env.scene[foot_asset_cfg.name]
    feet_height = torch.min(foot_asset.data.body_pos_w[:, foot_asset_cfg.body_ids, 2], dim=1)[0]
    # 左右脚局部 height scanner 命中高度；无效 ray 用极小值替代，避免 max 时被选中。
    left_sensor_data = env.scene[left_height_scanner_cfg.name].data.ray_hits_w[..., 2]
    left_sensor_data = torch.where(torch.isfinite(left_sensor_data), left_sensor_data, -1.0e6)
    right_sensor_data = env.scene[right_height_scanner_cfg.name].data.ray_hits_w[..., 2]
    right_sensor_data = torch.where(torch.isfinite(right_sensor_data), right_sensor_data, -1.0e6)
    # 两只脚扫描器中看到的最高地形高度，表示脚附近可能需要抬起跨越的局部台阶/障碍。
    terrain_height = torch.maximum(
        torch.max(left_sensor_data.reshape(left_sensor_data.shape[0], -1), dim=-1)[0],
        torch.max(right_sensor_data.reshape(right_sensor_data.shape[0], -1), dim=-1)[0],
    )
    # rise = 地形高于脚的部分，减去 min_rise 死区，再裁剪到 max_rise。
    rise = torch.clamp(terrain_height - feet_height - min_rise, min=0.0, max=max_rise)
    # 如果完全没有有效地形命中，返回 0，避免极小值参与奖励。
    return torch.where(terrain_height > -1.0e5, rise, torch.zeros_like(rise))


def _rise_with_memory(env: ManagerBasedRLEnv, rise: torch.Tensor, memory_decay: float) -> torch.Tensor:
    """内部辅助函数 `_rise_with_memory`，用于拆分 parkour 主流程中的局部计算步骤。"""
    # 同一个仿真 step 内多个奖励项可能都会调用 upcoming_terrain_rise，用 cache 避免重复计算。
    cache_name = "_parkour_upcoming_terrain_rise_cache"
    step_count = int(getattr(env, "common_step_counter", -1))
    cache = getattr(env, cache_name, None)
    if cache is not None and cache.get("step_count") == step_count:
        return cache["rise"]

    # memory 让相机短暂看不到边缘时，仍保留上一帧的上坡/台阶信息。
    memory_name = "_parkour_upcoming_terrain_rise_memory"
    memory = getattr(env, memory_name, None)
    if memory is None or memory.shape != rise.shape:
        memory = torch.zeros_like(rise)
    # 当前 rise 和衰减后的历史 rise 取最大，保持“前方有高地形”的短期记忆。
    rise_with_memory = torch.maximum(rise, memory * memory_decay)
    setattr(env, memory_name, rise_with_memory.detach())
    setattr(env, cache_name, {"step_count": step_count, "rise": rise_with_memory})
    return rise_with_memory


def _signed_delta_with_memory(env: ManagerBasedRLEnv, delta: torch.Tensor, memory_decay: float) -> torch.Tensor:
    """Keep a short signed memory of visible stair height changes."""
    # signed delta 可正可负：正数表示上台阶，负数表示下台阶。
    cache_name = "_parkour_upcoming_terrain_delta_cache"
    step_count = int(getattr(env, "common_step_counter", -1))
    cache = getattr(env, cache_name, None)
    if cache is not None and cache.get("step_count") == step_count:
        return cache["delta"]

    memory_name = "_parkour_upcoming_terrain_delta_memory"
    memory = getattr(env, memory_name, None)
    if memory is None or memory.shape != delta.shape:
        memory = torch.zeros_like(delta)
    decayed_memory = memory * memory_decay
    # 保留绝对值更大的信号：如果当前检测更明显用当前，否则沿用衰减历史。
    delta_with_memory = torch.where(torch.abs(delta) >= torch.abs(decayed_memory), delta, decayed_memory)
    setattr(env, memory_name, delta_with_memory.detach())
    setattr(env, cache_name, {"step_count": step_count, "delta": delta_with_memory})
    return delta_with_memory


def upcoming_terrain_delta(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    foot_asset_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_forward: float = 0.15,
    max_forward: float = 1.0,
    lateral_width: float = 0.45,
    min_height_delta: float = 0.025,
    max_height_delta: float = 0.35,
    foot_height_offset: float = 0.04,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Estimate signed stair height ahead from camera rays: positive is up, negative is down."""
    # 从相机 ray hits 中计算每个命中点相对机器人前向/横向的位置。
    ray_hits, forward_dist, lateral_dist, finite = _finite_camera_ray_hits(env, sensor_cfg, asset_cfg)
    foot_asset = env.scene[foot_asset_cfg.name]
    # 用两只脚中更低的脚作为地形参考高度，避免身体高度变化影响台阶判断。
    foot_z = torch.min(foot_asset.data.body_pos_w[:, foot_asset_cfg.body_ids, 2], dim=1)[0]
    # 参考地面高度 = 脚高度 - offset，offset 近似脚底厚度/传感器高度偏移。
    terrain_ref_z = foot_z - foot_height_offset
    if ray_hits is None:
        # 没有相机命中时返回 0，并让 signed memory 自己衰减。
        return _signed_delta_with_memory(env, torch.zeros_like(terrain_ref_z), memory_decay)

    # 只关注机器人前方 min_forward~max_forward 且横向宽度范围内的地形点。
    in_front = (forward_dist > min_forward) & (forward_dist < max_forward) & (torch.abs(lateral_dist) < lateral_width)
    valid = finite & in_front
    # high_z 是前方窗口最高点，low_z 是前方窗口最低点。
    high_z = torch.max(torch.where(valid, ray_hits[..., 2], torch.full_like(ray_hits[..., 2], -1.0e6)), dim=1)[0]
    low_z = torch.min(torch.where(valid, ray_hits[..., 2], torch.full_like(ray_hits[..., 2], 1.0e6)), dim=1)[0]
    has_valid = high_z > -1.0e5

    # 上台阶高度：最高点比参考地面高多少。
    up_delta = torch.clamp(high_z - terrain_ref_z, min=0.0, max=max_height_delta)
    # 下台阶高度：参考地面比最低点高多少。
    down_delta = torch.clamp(terrain_ref_z - low_z, min=0.0, max=max_height_delta)
    # 上/下两个方向谁更明显，就采用谁；下台阶用负号表示。
    abs_delta = torch.maximum(up_delta, down_delta)
    signed_delta = torch.where(up_delta >= down_delta, up_delta, -down_delta)
    # 小于 min_height_delta 的高度变化视为平地噪声，置零。
    signed_delta = torch.where(abs_delta > min_height_delta, signed_delta, torch.zeros_like(signed_delta))
    # 没有有效 ray 命中的环境也置零。
    signed_delta = torch.where(has_valid, signed_delta, torch.zeros_like(signed_delta))
    return _signed_delta_with_memory(env, signed_delta, memory_decay)


def upcoming_terrain_rise(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    foot_asset_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_forward: float = 0.15,
    max_forward: float = 1.0,
    lateral_width: float = 0.45,
    min_rise: float = 0.04,
    max_rise: float = 0.35,
    memory_decay: float = 0.99,
    left_height_scanner_cfg: SceneEntityCfg | None = None,
    right_height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Estimate higher terrain ahead and keep a short memory for camera blind spots near edges."""
    # 中文说明：upcoming_terrain_rise 函数，负责 parkour 任务中的对应计算或配置逻辑。
    # 只估计“前方是否有更高地形”，不关心下台阶；输出非负 rise。
    ray_hits, forward_dist, lateral_dist, finite = _finite_camera_ray_hits(env, sensor_cfg, asset_cfg)
    foot_asset = env.scene[foot_asset_cfg.name]
    # 以当前较低脚高度作为越障参考。
    feet_height = torch.min(foot_asset.data.body_pos_w[:, foot_asset_cfg.body_ids, 2], dim=1)[0]
    if ray_hits is None:
        # 没有相机时，如果脚部 height scanner 可用，就退化到脚边局部扫描。
        if left_height_scanner_cfg is None or right_height_scanner_cfg is None:
            return _rise_with_memory(env, torch.zeros_like(feet_height), memory_decay)
        scanner_rise = _foot_scanner_terrain_rise(
            env, left_height_scanner_cfg, right_height_scanner_cfg, foot_asset_cfg, min_rise, max_rise
        )
        return _rise_with_memory(env, scanner_rise, memory_decay)

    # 从相机点云中筛选机器人前方、身体宽度内的区域。
    in_front = (forward_dist > min_forward) & (forward_dist < max_forward) & (torch.abs(lateral_dist) < lateral_width)
    valid = finite & in_front
    # 无效点填极小值，然后取窗口最高地形点。
    terrain_z = torch.where(valid, ray_hits[..., 2], torch.full_like(ray_hits[..., 2], -1.0e6))
    max_terrain_z = torch.max(terrain_z, dim=1)[0]
    # 最高点比脚高出 min_rise 以上才算真正需要抬脚/抬身体。
    camera_rise = torch.clamp(max_terrain_z - feet_height - min_rise, min=0.0, max=max_rise)
    rise = camera_rise
    if left_height_scanner_cfg is not None and right_height_scanner_cfg is not None:
        # 融合脚边 height scanner，弥补相机在近距离边缘处可能看不到的问题。
        scanner_rise = _foot_scanner_terrain_rise(
            env, left_height_scanner_cfg, right_height_scanner_cfg, foot_asset_cfg, min_rise, max_rise
        )
        rise = torch.maximum(camera_rise, scanner_rise)
    # 如果相机窗口完全没有有效点，camera_rise 不能使用。
    rise = torch.where(max_terrain_z > -1.0e5, rise, torch.zeros_like(rise))
    return _rise_with_memory(env, rise, memory_decay)


def feet_air_time(
    env, command_name: str, vel_threshold: float, sensor_cfg: SceneEntityCfg, max_reward: float | None = None
) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # 中文说明：feet_air_time 函数，负责 parkour 任务中的对应计算或配置逻辑。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # current_air_time/current_contact_time 分别记录每只脚连续离地/接触的时间。
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    # 接触脚用 contact_time，摆动脚用 air_time，得到每只脚当前状态持续多久。
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    # 双足机器人理想行走常有单支撑阶段：只有一只脚接触地面。
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    # 单支撑时取两只脚状态持续时间的较小值，鼓励稳定、持续的交替步态。
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    if max_reward is not None:
        # 上限裁剪，避免长时间单脚站立拿过大奖励。
        reward = torch.clamp(reward, max=max_reward)
    # 静止命令下不给 air-time 奖励，避免机器人没命令时也故意抬脚。
    reward *= torch.logical_or(
        torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > vel_threshold,
        torch.abs(env.command_manager.get_command(command_name)[:, 2]) > vel_threshold,
    )
    return reward


def stand_still(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.15,
    offset: float = 1.0,
) -> torch.Tensor:
    """Penalize moving when there is no velocity command."""
    # 中文说明：stand_still 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset = env.scene[asset_cfg.name]
    # dof_error 衡量当前姿态偏离默认站姿多少。
    dof_error = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    # 只有速度命令接近 0 时才惩罚；offset 以内的轻微姿态偏差不惩罚。
    return (
        (dof_error - offset)
        * (torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) < threshold)
        * (torch.abs(env.command_manager.get_command(command_name)[:, 2]) < threshold)
    )


def feet_close_xy_gauss(
    env: ManagerBasedRLEnv, threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), std: float = 0.1
) -> torch.Tensor:
    """Penalize when feet are too close together in the y distance."""
    # 中文说明：feet_close_xy_gauss 函数，负责 parkour 任务中的对应计算或配置逻辑。
    # 取左右脚的世界系 xy 坐标。
    asset = env.scene[asset_cfg.name]

    left_foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :2]
    right_foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :2]
    heading_w = asset.data.heading_w

    # 根据机器人 heading 手动构造世界->机器人 yaw 平面旋转。
    cos_heading = torch.cos(heading_w)
    sin_heading = torch.sin(heading_w)

    # 把左脚 xy 坐标旋到机器人 heading frame。
    left_foot_robot_frame = torch.stack(
        [
            cos_heading * left_foot_xy[:, 0] + sin_heading * left_foot_xy[:, 1],
            -sin_heading * left_foot_xy[:, 0] + cos_heading * left_foot_xy[:, 1],
        ],
        dim=1,
    )

    # 把右脚 xy 坐标旋到机器人 heading frame。
    right_foot_robot_frame = torch.stack(
        [
            cos_heading * right_foot_xy[:, 0] + sin_heading * right_foot_xy[:, 1],
            -sin_heading * right_foot_xy[:, 0] + cos_heading * right_foot_xy[:, 1],
        ],
        dim=1,
    )

    # 只关心机器人横向 y 距离，脚太近会导致不稳定或交叉。
    feet_distance_y = torch.abs(left_foot_robot_frame[:, 1] - right_foot_robot_frame[:, 1])

    # 小于 threshold 时返回负值惩罚，距离足够大时趋近 0。
    return torch.exp(-torch.clamp(threshold - feet_distance_y, min=0.0) / std**2) - 1


def feet_lateral_distance_gauss(
    env: ManagerBasedRLEnv,
    target_width: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std: float = 0.08,
) -> torch.Tensor:
    """Reward the lateral distance between feet staying close to a target width."""
    # 中文说明：feet_lateral_distance_gauss 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset = env.scene[asset_cfg.name]

    # 直接在世界 xy 中计算左右脚差向量，再投影到机器人左向。
    left_foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :2]
    right_foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :2]
    heading_w = asset.data.heading_w
    left_w = torch.stack([-torch.sin(heading_w), torch.cos(heading_w)], dim=1)

    # 横向脚距越接近 target_width，奖励越接近 1。
    feet_distance_y = torch.abs(torch.sum((left_foot_xy - right_foot_xy) * left_w, dim=1))
    return torch.exp(-torch.square((feet_distance_y - target_width) / std))


def feet_crossing_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_side_distance: float = 0.04,
) -> torch.Tensor:
    """Penalize feet crossing the body midline in the robot heading frame."""
    # 中文说明：feet_crossing_penalty 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset = env.scene[asset_cfg.name]

    # 将双脚位置转到以 root 为原点、heading 为朝向的局部平面坐标。
    foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids, :2]
    root_xy = asset.data.root_pos_w[:, :2]
    heading_w = asset.data.heading_w
    left_w = torch.stack([-torch.sin(heading_w), torch.cos(heading_w)], dim=1)
    foot_y_b = torch.sum((foot_xy - root_xy.unsqueeze(1)) * left_w.unsqueeze(1), dim=-1)

    # 默认 body_ids[0] 是左脚，应该在 +y；body_ids[1] 是右脚，应该在 -y。
    left_y = foot_y_b[:, 0]
    right_y = foot_y_b[:, 1]
    scale = max(min_side_distance, 1.0e-6)
    # 左脚太靠中线/越到右侧、右脚太靠中线/越到左侧都会被惩罚。
    left_violation = torch.clamp(min_side_distance - left_y, min=0.0) / scale
    right_violation = torch.clamp(min_side_distance + right_y, min=0.0) / scale
    return torch.square(left_violation) + torch.square(right_violation)


def heading_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Compute the heading error between the robot's current heading and the goal heading."""
    # 中文说明：heading_error 函数，负责 parkour 任务中的对应计算或配置逻辑。
    # 这里直接返回命令 yaw_rate 的绝对值；配置中通常作为 penalty，抑制频繁转向命令。
    ang_vel_cmd = torch.abs(env.command_manager.get_command(command_name)[:, 2])
    return ang_vel_cmd


def dont_wait(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_threshold: float = 0.3,
) -> torch.Tensor:
    """Penalize standing still when there is a forward velocity command."""
    # 中文说明：dont_wait 函数，负责 parkour 任务中的对应计算或配置逻辑。
    # 当命令要求向前走，但机器人 base x 速度太小甚至为负时，给予等待/倒退惩罚。
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel_cmd_x = env.command_manager.get_command(command_name)[:, 0]
    lin_vel_x = asset.data.root_lin_vel_b[:, 0]
    return (lin_vel_cmd_x > command_threshold) * (
        (lin_vel_x < 0.15).float() + (lin_vel_x < 0).float() + (lin_vel_x < -0.15).float()
    )


def feet_orientation_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward feet being oriented vertically when in contact with the ground."""
    # 中文说明：feet_orientation_contact 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset: RigidObject = env.scene[asset_cfg.name]
    # 将世界重力方向投影到脚坐标系；如果脚底水平，重力应主要落在脚局部 z 轴。
    left_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0], :]
    left_projected_gravity = quat_apply_inverse(left_quat, asset.data.GRAVITY_VEC_W)
    right_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[1], :]
    right_projected_gravity = quat_apply_inverse(right_quat, asset.data.GRAVITY_VEC_W)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # 只在脚接触地面时惩罚脚姿态；摆动脚不参与。
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1

    # projected_gravity 的 xy 分量越大，说明脚越倾斜。
    return (
        torch.sum(torch.square(left_projected_gravity[:, :2]), dim=-1) ** 0.5 * is_contact[:, 0]
        + torch.sum(torch.square(right_projected_gravity[:, :2]), dim=-1) ** 0.5 * is_contact[:, 1]
    )


def feet_at_plane(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset=0.035,
) -> torch.Tensor:
    """Reward feet being at certain height above the ground plane."""
    # 中文说明：feet_at_plane 函数，负责 parkour 任务中的对应计算或配置逻辑。
    # 只对接触脚计算脚底到局部扫描地面的高度差。
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    # 左右脚 height scanner 的 z 命中值，inf 表示未命中，这里替换成 0 防止传播异常。
    left_sensor = env.scene[left_height_scanner_cfg.name]
    left_sensor_data = left_sensor.data.ray_hits_w[..., 2]
    left_sensor_data = torch.where(torch.isinf(left_sensor_data), 0.0, left_sensor_data)
    right_sensor = env.scene[right_height_scanner_cfg.name]
    right_sensor_data = right_sensor.data.ray_hits_w[..., 2]
    right_sensor_data = torch.where(torch.isinf(right_sensor_data), 0.0, right_sensor_data)
    left_height = asset.data.body_pos_w[:, asset_cfg.body_ids[0], 2]
    right_height = asset.data.body_pos_w[:, asset_cfg.body_ids[1], 2]

    # 接触脚高于地形 height_offset 以上的部分会被累计，过大时裁剪到 0.3。
    left_reward = (
        torch.clamp(left_height.unsqueeze(-1) - left_sensor_data - height_offset, min=0.0, max=0.3) * is_contact[:, 0:1]
    )
    right_reward = (
        torch.clamp(right_height.unsqueeze(-1) - right_sensor_data - height_offset, min=0.0, max=0.3)
        * is_contact[:, 1:2]
    )
    return torch.sum(left_reward, dim=-1) + torch.sum(right_reward, dim=-1)


def swing_foot_clearance(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 0.12,
    std: float = 0.06,
    vel_threshold: float = 0.15,
    terrain_margin: float = 0.02,
) -> torch.Tensor:
    """Reward swing feet for clearing the local terrain instead of shuffling close to the ground."""
    # 中文说明：swing_foot_clearance 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset: RigidObject = env.scene[asset_cfg.name]
    # 根据接触力判断每只脚是否接触；非接触脚就是 swing foot。
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    is_swing = ~is_contact

    # 使用左右脚局部 height scanner 找到脚附近最高地形高度。
    left_sensor_data = env.scene[left_height_scanner_cfg.name].data.ray_hits_w[..., 2]
    left_sensor_data = torch.where(torch.isfinite(left_sensor_data), left_sensor_data, -1.0e6)
    right_sensor_data = env.scene[right_height_scanner_cfg.name].data.ray_hits_w[..., 2]
    right_sensor_data = torch.where(torch.isfinite(right_sensor_data), right_sensor_data, -1.0e6)
    terrain_heights = torch.stack(
        [
            torch.max(left_sensor_data.reshape(left_sensor_data.shape[0], -1), dim=-1)[0],
            torch.max(right_sensor_data.reshape(right_sensor_data.shape[0], -1), dim=-1)[0],
        ],
        dim=1,
    )
    foot_heights = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    # clearance 是脚相对局部地形的净空，减 terrain_margin 留一点安全余量。
    clearance = foot_heights - terrain_heights - terrain_margin

    # 净空接近 target_height 时奖励最大，太低/太高都会变小。
    clearance_reward = torch.exp(-torch.square((clearance - target_height) / std))
    moving = _moving_command(env, command_name, vel_threshold)
    # 只奖励摆动脚，并且只有移动命令下生效。
    return torch.sum(clearance_reward * is_swing.float(), dim=1) * moving.float()


def adaptive_uphill_swing_clearance(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    camera_sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    base_target_height: float = 0.13,
    rise_scale: float = 0.75,
    max_target_height: float = 0.28,
    std: float = 0.07,
    vel_threshold: float = 0.15,
    terrain_margin: float = 0.02,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Increase swing clearance when the camera sees higher terrain ahead."""
    # 中文说明：adaptive_uphill_swing_clearance 函数，负责 parkour 任务中的对应计算或配置逻辑。
    # 先估计前方高出当前脚底的地形高度 rise。
    rise = upcoming_terrain_rise(
        env,
        sensor_cfg=camera_sensor_cfg,
        foot_asset_cfg=asset_cfg,
        asset_cfg=SceneEntityCfg("robot"),
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )
    # 上坡/上台阶越高，摆动脚目标净空越高，但不超过 max_target_height。
    target_height = torch.clamp(base_target_height + rise_scale * rise, max=max_target_height)

    asset = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    is_swing = ~is_contact

    # 用脚边 scanner 估计每只脚附近的地形高度。
    left_sensor_data = env.scene[left_height_scanner_cfg.name].data.ray_hits_w[..., 2]
    left_sensor_data = torch.where(torch.isfinite(left_sensor_data), left_sensor_data, -1.0e6)
    right_sensor_data = env.scene[right_height_scanner_cfg.name].data.ray_hits_w[..., 2]
    right_sensor_data = torch.where(torch.isfinite(right_sensor_data), right_sensor_data, -1.0e6)
    terrain_heights = torch.stack(
        [
            torch.max(left_sensor_data.reshape(left_sensor_data.shape[0], -1), dim=-1)[0],
            torch.max(right_sensor_data.reshape(right_sensor_data.shape[0], -1), dim=-1)[0],
        ],
        dim=1,
    )
    foot_heights = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    clearance = foot_heights - terrain_heights - terrain_margin

    # 和 swing_foot_clearance 类似，只是 target_height 会随前方 rise 自适应增加。
    clearance_reward = torch.exp(-torch.square((clearance - target_height.unsqueeze(-1)) / std))
    moving = _moving_command(env, command_name, vel_threshold)
    uphill = rise > 0.0
    # 只有移动且前方确实有上升地形时才激活。
    return torch.sum(clearance_reward * is_swing.float(), dim=1) * moving.float() * uphill.float()


def step_length_biped(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_length: float = 0.14,
    max_length: float = 0.36,
    vel_threshold: float = 0.15,
) -> torch.Tensor:
    """Reward fore-aft foot separation during single support to discourage tiny shuffling steps."""
    # 中文说明：step_length_biped 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset: RigidObject = env.scene[asset_cfg.name]
    # 左右脚在世界 xy 平面的位置。
    left_foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :2]
    right_foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :2]
    heading_w = asset.data.heading_w
    forward_w = torch.stack([torch.cos(heading_w), torch.sin(heading_w)], dim=1)
    # 沿机器人前进方向的左右脚前后距离。
    step_length = torch.abs(torch.sum((left_foot_xy - right_foot_xy) * forward_w, dim=1))
    # min_length 以下奖励 0，max_length 以上奖励 1，中间线性增长。
    step_reward = torch.clamp((step_length - min_length) / (max_length - min_length), min=0.0, max=1.0)

    # 只在单支撑阶段奖励步长，避免双脚站立时靠拉开脚距刷奖励。
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    single_stance = torch.sum(is_contact.int(), dim=1) == 1

    moving = _moving_command(env, command_name, vel_threshold)
    return step_reward * single_stance.float() * moving.float()


def uphill_base_lift(
    env: ManagerBasedRLEnv,
    command_name: str,
    camera_sensor_cfg: SceneEntityCfg,
    foot_asset_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    vel_threshold: float = 0.15,
    max_up_vel: float = 0.35,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Reward lifting the body only when higher terrain is visible ahead."""
    # 中文说明：uphill_base_lift 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset = env.scene[asset_cfg.name]
    # 前方有上升地形时，奖励 root z 方向向上速度。
    rise = upcoming_terrain_rise(
        env,
        camera_sensor_cfg,
        foot_asset_cfg,
        asset_cfg,
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )
    moving = _moving_command(env, command_name, vel_threshold)
    # root world z 速度裁剪到 [0, max_up_vel] 后归一化。
    up_vel = torch.clamp(asset.data.root_lin_vel_w[:, 2], min=0.0, max=max_up_vel) / max_up_vel
    return up_vel * moving.float() * (rise > 0.0).float()


def uphill_forward_progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    camera_sensor_cfg: SceneEntityCfg,
    foot_asset_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    vel_threshold: float = 0.15,
    target_forward_vel: float = 0.45,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Reward forward body motion while climbing visible/remembered rising terrain."""
    # 中文说明：uphill_forward_progress 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset = env.scene[asset_cfg.name]
    # 只有前方有上升地形时，才奖励向前推进。
    rise = upcoming_terrain_rise(
        env,
        camera_sensor_cfg,
        foot_asset_cfg,
        asset_cfg,
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )
    moving = _moving_command(env, command_name, vel_threshold)
    # base-frame x 速度裁剪到 [0, target_forward_vel] 后归一化。
    forward_vel = torch.clamp(asset.data.root_lin_vel_b[:, 0], min=0.0, max=target_forward_vel) / target_forward_vel
    return forward_vel * moving.float() * (rise > 0.0).float()


def uphill_forward_foot_placement(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    camera_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_forward: float = 0.10,
    target_forward: float = 0.30,
    vel_threshold: float = 0.15,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Reward the swing foot moving ahead of the body when climbing upward terrain."""
    # 中文说明：uphill_forward_foot_placement 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset = env.scene[asset_cfg.name]
    # 前方有上升地形时，鼓励摆动脚提前伸到身体前方。
    rise = upcoming_terrain_rise(
        env,
        camera_sensor_cfg,
        asset_cfg,
        SceneEntityCfg("robot"),
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )

    # 计算每只脚在机器人 heading 方向上的相对前后位置。
    foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids, :2]
    root_xy = asset.data.root_pos_w[:, :2]
    heading_w = asset.data.heading_w
    forward_w = torch.stack([torch.cos(heading_w), torch.sin(heading_w)], dim=1)
    foot_forward = torch.sum((foot_xy - root_xy.unsqueeze(1)) * forward_w.unsqueeze(1), dim=-1)

    # 找出摆动脚，并只看摆动脚的前伸距离。
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    is_swing = ~is_contact
    swing_forward = torch.max(torch.where(is_swing, foot_forward, torch.full_like(foot_forward, -1.0)), dim=1)[0]
    # 前伸超过 target_forward 后奖励饱和。
    placement = torch.clamp((swing_forward - min_forward) / (target_forward - min_forward), min=0.0, max=1.0)

    moving = _moving_command(env, command_name, vel_threshold)
    return placement * moving.float() * (rise > 0.0).float()


def uphill_forward_foothold(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    camera_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_forward: float = 0.08,
    target_forward: float = 0.30,
    min_height_gain: float = 0.035,
    target_height_gain: float = 0.16,
    vel_threshold: float = 0.15,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Reward actually placing a contacting foot forward and higher during uphill climbing."""
    # 中文说明：uphill_forward_foothold 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset = env.scene[asset_cfg.name]
    # foothold 奖励比 placement 更严格：必须有一只接触脚既在前方又比另一只脚更高。
    rise = upcoming_terrain_rise(
        env,
        camera_sensor_cfg,
        asset_cfg,
        SceneEntityCfg("robot"),
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )

    # 计算每只脚相对 root 的前向距离。
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    root_xy = asset.data.root_pos_w[:, :2]
    heading_w = asset.data.heading_w
    forward_w = torch.stack([torch.cos(heading_w), torch.sin(heading_w)], dim=1)
    foot_forward = torch.sum((foot_pos[..., :2] - root_xy.unsqueeze(1)) * forward_w.unsqueeze(1), dim=-1)
    forward_score = torch.clamp((foot_forward - min_forward) / (target_forward - min_forward), min=0.0, max=1.0)

    # 计算每只脚相对较低脚的高度差，表示是否真的踩到了高一级位置。
    lower_foot_height = torch.min(foot_pos[..., 2], dim=1)[0].unsqueeze(1)
    height_gain = foot_pos[..., 2] - lower_foot_height
    height_score = torch.clamp(
        (height_gain - min_height_gain) / (target_height_gain - min_height_gain), min=0.0, max=1.0
    )

    # 只有接触脚才算 foothold；摆动脚不算已经踩稳。
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    foothold_score = torch.max(forward_score * height_score * is_contact.float(), dim=1)[0]

    moving = _moving_command(env, command_name, vel_threshold)
    return foothold_score * moving.float() * (rise > min_height_gain).float()


def uphill_trailing_foot_swing(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    camera_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_forward: float = 0.08,
    target_forward: float = 0.30,
    min_height_gain: float = 0.02,
    target_height_gain: float = 0.12,
    min_follow_forward: float = -0.08,
    target_follow_forward: float = 0.12,
    min_clearance: float = 0.04,
    target_clearance: float = 0.12,
    terrain_margin: float = 0.02,
    vel_threshold: float = 0.15,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Reward the lower trailing foot lifting and following after one foot has reached an uphill foothold."""
    # 当前面的接触脚已经踩到高处时，只奖励另一只脚离地、抬高并向前跟上。
    asset = env.scene[asset_cfg.name]
    rise = upcoming_terrain_rise(
        env,
        camera_sensor_cfg,
        asset_cfg,
        SceneEntityCfg("robot"),
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )

    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    root_xy = asset.data.root_pos_w[:, :2]
    heading_w = asset.data.heading_w
    forward_w = torch.stack([torch.cos(heading_w), torch.sin(heading_w)], dim=1)
    foot_forward = torch.sum((foot_pos[..., :2] - root_xy.unsqueeze(1)) * forward_w.unsqueeze(1), dim=-1)
    forward_score = torch.clamp((foot_forward - min_forward) / (target_forward - min_forward), min=0.0, max=1.0)

    lower_foot_height = torch.min(foot_pos[..., 2], dim=1)[0].unsqueeze(1)
    height_gain = foot_pos[..., 2] - lower_foot_height
    height_score = torch.clamp(
        (height_gain - min_height_gain) / (target_height_gain - min_height_gain), min=0.0, max=1.0
    )

    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    lead_score, lead_idx = torch.max(forward_score * height_score * is_contact.float(), dim=1)
    lead_active = lead_score > 0.0

    env_ids = torch.arange(foot_pos.shape[0], device=foot_pos.device)
    trailing_idx = 1 - lead_idx
    trailing_is_swing = ~is_contact[env_ids, trailing_idx]
    trailing_forward = foot_forward[env_ids, trailing_idx]
    follow_score = torch.clamp(
        (trailing_forward - min_follow_forward) / (target_follow_forward - min_follow_forward), min=0.0, max=1.0
    )

    left_sensor_data = env.scene[left_height_scanner_cfg.name].data.ray_hits_w[..., 2]
    left_sensor_data = torch.where(torch.isfinite(left_sensor_data), left_sensor_data, -1.0e6)
    right_sensor_data = env.scene[right_height_scanner_cfg.name].data.ray_hits_w[..., 2]
    right_sensor_data = torch.where(torch.isfinite(right_sensor_data), right_sensor_data, -1.0e6)
    terrain_heights = torch.stack(
        [
            torch.max(left_sensor_data.reshape(left_sensor_data.shape[0], -1), dim=-1)[0],
            torch.max(right_sensor_data.reshape(right_sensor_data.shape[0], -1), dim=-1)[0],
        ],
        dim=1,
    )
    trailing_terrain_height = terrain_heights[env_ids, trailing_idx]
    trailing_clearance = foot_pos[env_ids, trailing_idx, 2] - trailing_terrain_height - terrain_margin
    clearance_score = torch.clamp(
        (trailing_clearance - min_clearance) / (target_clearance - min_clearance), min=0.0, max=1.0
    )
    clearance_score = torch.where(trailing_terrain_height > -1.0e5, clearance_score, torch.zeros_like(clearance_score))

    moving = _moving_command(env, command_name, vel_threshold)
    return (
        lead_active.float()
        * trailing_is_swing.float()
        * clearance_score
        * follow_score
        * moving.float()
        * (rise > min_height_gain).float()
    )


def uphill_stalled_foothold_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    camera_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_forward: float = 0.08,
    target_forward: float = 0.30,
    min_height_gain: float = 0.02,
    target_height_gain: float = 0.12,
    min_forward_gap: float = 0.10,
    target_forward_gap: float = 0.35,
    vel_threshold: float = 0.15,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Penalize staying split across a high foothold while the trailing foot remains planted behind."""
    # 如果一只脚已经在前方高处接触，而另一只脚还长期低处接触，就按 step 施加惩罚。
    asset = env.scene[asset_cfg.name]
    rise = upcoming_terrain_rise(
        env,
        camera_sensor_cfg,
        asset_cfg,
        SceneEntityCfg("robot"),
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )

    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    root_xy = asset.data.root_pos_w[:, :2]
    heading_w = asset.data.heading_w
    forward_w = torch.stack([torch.cos(heading_w), torch.sin(heading_w)], dim=1)
    foot_forward = torch.sum((foot_pos[..., :2] - root_xy.unsqueeze(1)) * forward_w.unsqueeze(1), dim=-1)
    forward_score = torch.clamp((foot_forward - min_forward) / (target_forward - min_forward), min=0.0, max=1.0)

    lower_foot_height = torch.min(foot_pos[..., 2], dim=1)[0].unsqueeze(1)
    height_gain = foot_pos[..., 2] - lower_foot_height
    height_score = torch.clamp(
        (height_gain - min_height_gain) / (target_height_gain - min_height_gain), min=0.0, max=1.0
    )

    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    lead_score, lead_idx = torch.max(forward_score * height_score * is_contact.float(), dim=1)
    lead_active = lead_score > 0.0

    env_ids = torch.arange(foot_pos.shape[0], device=foot_pos.device)
    trailing_idx = 1 - lead_idx
    trailing_contact = is_contact[env_ids, trailing_idx]
    forward_gap = foot_forward[env_ids, lead_idx] - foot_forward[env_ids, trailing_idx]
    gap_score = torch.clamp(
        (forward_gap - min_forward_gap) / (target_forward_gap - min_forward_gap), min=0.0, max=1.0
    )

    moving = _moving_command(env, command_name, vel_threshold)
    return lead_active.float() * trailing_contact.float() * gap_score * moving.float() * (rise > min_height_gain).float()


def stair_forward_foothold(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    camera_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg | None = None,
    right_height_scanner_cfg: SceneEntityCfg | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    direction: str = "both",
    min_forward: float = 0.08,
    target_forward: float = 0.30,
    min_height_change: float = 0.025,
    target_height_change: float = 0.10,
    min_stair_delta: float = 0.025,
    max_stair_delta: float = 0.35,
    foot_height_offset: float = 0.04,
    vel_threshold: float = 0.15,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Reward contacting a forward foot on the next stair tread, up or down."""
    # 这个奖励支持上台阶、下台阶或二者都启用；signed stair_delta 决定当前激活方向。
    asset = env.scene[asset_cfg.name]
    # signed delta: 正数表示前方高，负数表示前方低。
    stair_delta = upcoming_terrain_delta(
        env,
        camera_sensor_cfg,
        asset_cfg,
        SceneEntityCfg("robot"),
        min_height_delta=min_stair_delta,
        max_height_delta=max_stair_delta,
        foot_height_offset=foot_height_offset,
        memory_decay=memory_decay,
    )
    # rise 是非负上升高度，用作上台阶的补充检测信号。
    rise = upcoming_terrain_rise(
        env,
        camera_sensor_cfg,
        asset_cfg,
        SceneEntityCfg("robot"),
        min_rise=min_stair_delta,
        max_rise=max_stair_delta,
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )

    # 每只脚相对 root 的前向距离，越靠前越接近下一阶落脚点。
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    root_xy = asset.data.root_pos_w[:, :2]
    heading_w = asset.data.heading_w
    forward_w = torch.stack([torch.cos(heading_w), torch.sin(heading_w)], dim=1)
    foot_forward = torch.sum((foot_pos[..., :2] - root_xy.unsqueeze(1)) * forward_w.unsqueeze(1), dim=-1)
    forward_score = torch.clamp((foot_forward - min_forward) / (target_forward - min_forward), min=0.0, max=1.0)

    # 上台阶时希望接触脚比另一只脚高；下台阶时希望接触脚比另一只脚低。
    lower_foot_height = torch.min(foot_pos[..., 2], dim=1)[0].unsqueeze(1)
    higher_foot_height = torch.max(foot_pos[..., 2], dim=1)[0].unsqueeze(1)
    up_height_change = foot_pos[..., 2] - lower_foot_height
    down_height_change = higher_foot_height - foot_pos[..., 2]
    up_height_score = torch.clamp(
        (up_height_change - min_height_change) / (target_height_change - min_height_change), min=0.0, max=1.0
    )
    down_height_score = torch.clamp(
        (down_height_change - min_height_change) / (target_height_change - min_height_change), min=0.0, max=1.0
    )

    # 只统计接触脚，确保奖励的是“已经踩到台阶面”，不是空中摆动脚。
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    up_score = torch.max(forward_score * up_height_score * is_contact.float(), dim=1)[0]
    down_score = torch.max(forward_score * down_height_score * is_contact.float(), dim=1)[0]

    if direction == "up":
        # 仅上台阶激活：前方高地形或 rise 检测到上升。
        active = torch.logical_or(stair_delta > min_stair_delta, rise > min_stair_delta)
        foothold_score = up_score
    elif direction == "down":
        # 仅下台阶激活：signed delta 为明显负值。
        active = stair_delta < -min_stair_delta
        foothold_score = down_score
    elif direction == "both":
        # 同时支持上下台阶，根据当前地形方向选择对应 score。
        up_active = torch.logical_or(stair_delta > min_stair_delta, rise > min_stair_delta)
        down_active = stair_delta < -min_stair_delta
        active = torch.logical_or(up_active, down_active)
        foothold_score = torch.where(up_active, up_score, down_score)
    else:
        raise ValueError(f"Unsupported stair foothold direction: {direction}")

    moving = _moving_command(env, command_name, vel_threshold)
    return foothold_score * active.float() * moving.float()


def uphill_backward_swing_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    contact_sensor_cfg: SceneEntityCfg,
    camera_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    allowed_backward: float = 0.08,
    vel_threshold: float = 0.15,
    memory_decay: float = 0.99,
) -> torch.Tensor:
    """Penalize swinging a foot backward while the policy is trying to climb uphill."""
    # 中文说明：uphill_backward_swing_penalty 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset = env.scene[asset_cfg.name]
    # 只有上升地形激活时才惩罚摆动脚后撤。
    rise = upcoming_terrain_rise(
        env,
        camera_sensor_cfg,
        asset_cfg,
        SceneEntityCfg("robot"),
        memory_decay=memory_decay,
        left_height_scanner_cfg=left_height_scanner_cfg,
        right_height_scanner_cfg=right_height_scanner_cfg,
    )

    # 计算每只脚相对 root 的前向距离，负数表示脚在身体后方。
    foot_xy = asset.data.body_pos_w[:, asset_cfg.body_ids, :2]
    root_xy = asset.data.root_pos_w[:, :2]
    heading_w = asset.data.heading_w
    forward_w = torch.stack([torch.cos(heading_w), torch.sin(heading_w)], dim=1)
    foot_forward = torch.sum((foot_xy - root_xy.unsqueeze(1)) * forward_w.unsqueeze(1), dim=-1)

    # 只对摆动脚检查后撤；接触脚在身后可能是正常支撑。
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    is_swing = ~is_contact
    # 超过 allowed_backward 的后撤距离才惩罚。
    backward_error = torch.clamp(-foot_forward - allowed_backward, min=0.0)

    moving = _moving_command(env, command_name, vel_threshold)
    return torch.sum(backward_error * is_swing.float(), dim=1) * moving.float() * (rise > 0.0).float()


def base_height_relative_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    foot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize base height error relative to the feet so elevated terrain does not change the target."""
    # 中文说明：base_height_relative_l2 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_asset: RigidObject = env.scene[foot_asset_cfg.name]
    # 用 base 高度减双脚平均高度，而不是减世界 z=0，避免上台阶后仍被拉回固定世界高度。
    base_height = asset.data.root_pos_w[:, 2]
    feet_height = torch.mean(foot_asset.data.body_pos_w[:, foot_asset_cfg.body_ids, 2], dim=1)
    # 偏离目标相对高度越多，二次惩罚越大。
    return torch.square(base_height - feet_height - target_height)


def feet_contact_without_command(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    vel_threshold: float = 0.15,
) -> torch.Tensor:
    """Penalize standing on one foot when the command is near zero."""
    # 中文说明：feet_contact_without_command 函数，负责 parkour 任务中的对应计算或配置逻辑。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # 统计两只脚当前是否接触地面。
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1
    # 静止时希望两只脚都接触；缺几只脚就惩罚几分。
    missing_contacts = 2 - torch.sum(is_contact.int(), dim=1)
    command = env.command_manager.get_command(command_name)
    # 只有速度和 yaw 命令都接近 0 时，才认为是站立任务。
    standing = torch.logical_and(
        torch.norm(command[:, :2], dim=1) < vel_threshold, torch.abs(command[:, 2]) < vel_threshold
    )
    return missing_contacts.float() * standing.float()


def link_orientation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize non-flat link orientation using L2 squared kernel."""
    # 中文说明：link_orientation 函数，负责 parkour 任务中的对应计算或配置逻辑。
    asset: RigidObject = env.scene[asset_cfg.name]
    # 取指定 link 的姿态，把世界重力向量投影到 link 局部坐标系。
    link_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0], :]
    link_projected_gravity = quat_apply_inverse(link_quat, asset.data.GRAVITY_VEC_W)

    # 如果 link 平稳直立/水平，重力在局部 xy 上的分量应较小；xy 分量平方和作为姿态惩罚。
    return torch.sum(torch.square(link_projected_gravity[:, :2]), dim=1)
