"""motion reference 误差计算与插值工具函数。

这些函数被 reward、termination 和 command 复用，用来比较机器人当前状态与
MotionReferenceManager 当前目标帧之间的差异。注释重点说明：
- 读取的是机器人当前状态还是参考目标帧。
- 误差在哪个坐标系中计算。
- mask 如何屏蔽无效参考数据。
- 返回的是逐维 diff 还是标量 distance。
"""

from __future__ import annotations

import numpy as np
import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg

from instinctlab.utils.math import quat_angular_velocity, quat_slerp_batch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject

    from instinctlab.motion_reference import MotionReferenceManager


def get_base_position_distance(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    masking: bool = True,
    squared: bool = False,
    return_diff: bool = False,
) -> torch.Tensor:
    """计算 robot base 位置与目标帧参考 base 位置之间的距离或差值。

    Args:
        masking: whether to use the reference data's position mask in computing distance
        return_diff: if True, return the difference (3d) rather than the distance (scalar)
    Returns:
        diff/distance:
        (batch_size, 3) if return_diff is True
        (batch_size,) if return_diff is False
    """
    # 取出机器人和 motion reference。
    asset: RigidObject = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 机器人当前 base 世界系位置，形状 (batch_size, 3)。
    base_pos = asset.data.root_pos_w
    # 参考 base 世界系位置序列，形状 (batch_size, num_frames, 3)。
    ref_pos = motion_reference.data.base_pos_w
    # 取每个环境当前 aiming_frame_idx 对应的目标帧。
    ref_pos = ref_pos[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    # 三维位置差：当前机器人位置 - 参考位置。
    diff = base_pos - ref_pos  # (batch_size, 3)
    if masking:
        # xy 平面位置使用 base_pos_plane_mask 控制。
        diff[:, :2] *= motion_reference.data.base_pos_plane_mask[
            motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
        ].unsqueeze(1)
        # z 高度使用 base_pos_height_mask 控制。
        diff[:, 2] *= motion_reference.data.base_pos_height_mask[
            motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
        ]
    if return_diff:
        # 调用方需要逐轴误差时直接返回 diff。
        return diff

    if squared:
        # 返回平方距离。
        distance = torch.sum(torch.square(diff), dim=-1)
    else:
        # 返回欧氏距离。
        distance = torch.norm(diff, dim=-1)  # (batch_size,)
    return distance


def get_base_rotation_distance(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    difference_mode: Literal["box_minus", "axis_angle"] = "axis_angle",
    masking: bool = True,
) -> torch.Tensor:
    """计算 robot base 旋转与目标帧参考 base 旋转的角度距离。

    Args:
        masking: whether to use the reference data's rotation mask in computing distance
    Returns:
        (batch_size,) if return_diff is False
    """
    # 取出机器人和参考。
    asset: RigidObject = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 当前机器人 root 四元数，wxyz。
    base_rot = asset.data.root_quat_w
    # 目标帧参考 root 四元数。
    ref_rot = motion_reference.data.base_quat_w[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    # 根据配置选择四元数差异度量方式。
    if difference_mode == "box_minus":
        # box_minus 返回三维旋转差向量，这里取范数。
        diff = torch.norm(
            math_utils.quat_box_minus(base_rot.reshape(-1, 4), ref_rot.reshape(-1, 4)).reshape(-1, 3), dim=-1
        )  # (batch_size,)
    elif difference_mode == "axis_angle":
        # quat_error_magnitude 直接返回最小角度误差。
        diff = math_utils.quat_error_magnitude(base_rot.reshape(-1, 4), ref_rot.reshape(-1, 4))  # (batch_size,)

    if masking:
        # 如果目标帧无效，则旋转误差置零。
        diff *= motion_reference.data.validity[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    return diff  # (batch_size,)


def get_base_velocity_difference(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    masking: bool = True,
    anchor_frame: Literal["world", "robot", "reference"] = "world",
    return_diff: bool = False,
) -> torch.Tensor:
    """计算 base 线速度与目标帧参考速度的差异。

    ``anchor_frame`` 决定比较速度的坐标系：世界系、机器人当前 base 系或参考 base 系。

    Args:
        masking: whether to use the reference data's velocity mask in computing distance
        anchor_frame: the frame to calculate the velocity difference, can be "world", "robot" or "reference"
    Returns:
        velocity_diff: (batch_size, 3) if return_diff is True
    """
    # 取出机器人和参考。
    asset: RigidObject = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    if anchor_frame == "world":
        # 世界系：两者都用世界系线速度。
        base_vel = asset.data.root_lin_vel_w
        ref_base_vel = motion_reference.data.base_lin_vel_w[
            motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
        ]
    elif anchor_frame == "robot":
        # 机器人系：当前机器人速度直接使用 root_lin_vel_b。
        base_vel = asset.data.root_lin_vel_b
        # 参考世界速度投影到当前机器人 base 坐标系。
        anchor_quat = asset.data.root_quat_w
        ref_base_vel = math_utils.quat_apply_inverse(
            anchor_quat,
            motion_reference.data.base_lin_vel_w[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx],
        )
    elif anchor_frame == "reference":
        # 参考系：当前和参考速度都投影到参考 base 坐标系。
        anchor_quat = motion_reference.data.base_quat_w[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]
        base_vel = math_utils.quat_apply_inverse(anchor_quat, asset.data.root_lin_vel_w)
        ref_base_vel = math_utils.quat_apply_inverse(
            anchor_quat,
            motion_reference.data.base_lin_vel_w[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx],
        )
    else:
        raise ValueError(f"Unknown anchor frame: {anchor_frame}. Must be one of 'world', 'robot', or 'reference'.")
    # shape (batch_size, 3)

    # 速度差：当前速度 - 参考速度。
    vel_diff = base_vel - ref_base_vel  # (batch_size, 3)
    if masking:
        # 目标帧无效时速度误差置零。
        vel_diff *= motion_reference.data.validity[
            motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
        ].unsqueeze(1)
    if return_diff:
        # 返回逐轴速度差。
        return vel_diff  # (batch_size, 3)

    # 默认返回速度差范数。
    return torch.norm(vel_diff, dim=-1)  # (batch_size,)


def get_joint_position_difference(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    masking: bool = True,
) -> torch.Tensor:
    """计算关节位置与目标帧参考关节位置的差值。"""
    # 取出机器人和参考。
    asset: Articulation = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 当前机器人关节位置。
    joint_pos = asset.data.joint_pos
    # 目标帧参考关节位置。
    ref_joint_pos = motion_reference.data.joint_pos
    ref_joint_pos = ref_joint_pos[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    # 关节位置差：当前 - 参考。
    joint_diff = joint_pos - ref_joint_pos  # (batch_size, num_joints)
    if masking:
        # 只保留参考中有效的关节位置通道。
        joint_diff *= motion_reference.data.joint_pos_mask[
            motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
        ]
    # 最后按 reference_cfg.joint_ids 选择调用方关心的关节子集。
    joint_diff = joint_diff[:, reference_cfg.joint_ids]
    return joint_diff  # (batch_size, num_joints)


def get_joint_velocity_difference(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    masking: bool = True,
) -> torch.Tensor:
    """计算关节速度与目标帧参考关节速度的差值。"""
    # 取出机器人和参考。
    asset: Articulation = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 当前关节速度。
    joint_vel = asset.data.joint_vel
    # 目标帧参考关节速度。
    ref_joint_vel = motion_reference.data.joint_vel
    ref_joint_vel = ref_joint_vel[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    # 关节速度差：当前 - 参考。
    joint_diff = joint_vel - ref_joint_vel  # (batch_size, num_joints)
    if masking:
        # 使用 joint_vel_mask 和目标帧 validity 屏蔽无效速度参考。
        joint_diff *= motion_reference.data.joint_vel_mask[
            motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
        ]
        joint_diff *= motion_reference.data.validity[
            motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
        ].unsqueeze(1)
    # 选择指定关节子集。
    joint_diff = joint_diff[:, reference_cfg.joint_ids]
    if torch.isnan(joint_diff).any():
        # 速度差出现 NaN 通常说明 motion 数据或仿真状态已经异常。
        raise ValueError("Joint velocity difference contains NaN values.")
    return joint_diff  # (batch_size, num_joints)


def get_link_position_distance(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = False,
    masking: bool = True,
    squared: bool = False,
    return_diff: bool = False,
) -> torch.Tensor:
    """计算关注 link 位置与目标帧参考 link 位置之间的距离或差值。"""
    # 取出机器人和参考。
    asset: Articulation = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 按 motion_reference 配置的 link 名称查找机器人 body 索引，保持顺序一致。
    links = asset.find_bodies(motion_reference.cfg.link_of_interests, preserve_order=True)
    link_indices = links[0]
    # 当前 link 世界坐标位置。
    links_pos_w = asset.data.body_link_pos_w[:, link_indices]  # (batch_size, num_links, 3)
    # root 世界位姿，用于在需要时转到 base 坐标系。
    root_pos_w = asset.data.root_pos_w
    root_quat_w = asset.data.root_quat_w
    root_pos_w_inv, root_quat_w_inv = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w)
    if in_base_frame:
        # 将当前 link 世界位置转到当前机器人 base 局部坐标系。
        links_pos = math_utils.transform_points(
            links_pos_w,
            root_pos_w_inv,
            root_quat_w_inv,
        )
        # 参考 link 位置使用 base 坐标系版本。
        ref_links_pos = motion_reference.data.link_pos_b[
            motion_reference.ALL_INDICES,
            motion_reference.aiming_frame_idx,
        ]
    else:
        # 直接在世界坐标系中比较 link 位置。
        links_pos = links_pos_w
        ref_links_pos = motion_reference.data.link_pos_w[
            motion_reference.ALL_INDICES,
            motion_reference.aiming_frame_idx,
        ]

    # link 位置差：当前 - 参考。
    link_pos_diff = links_pos - ref_links_pos  # (batch_size, num_links, 3)
    if masking:
        # 根据 link_pos_mask 屏蔽无效 link。
        link_pos_diff *= motion_reference.data.link_pos_mask[
            motion_reference.ALL_INDICES,
            motion_reference.aiming_frame_idx,
        ].unsqueeze(-1)
    # 只保留配置要求的 link 子集。
    link_pos_diff = link_pos_diff[:, reference_cfg.body_ids]  # (batch_size, num_links, 3)
    if return_diff:
        # 返回三维差值。
        return link_pos_diff
    if squared:
        # 返回每个 link 的平方距离。
        return torch.sum(torch.square(link_pos_diff), dim=-1)
    else:
        # 返回每个 link 的欧氏距离。
        return torch.norm(link_pos_diff, dim=-1)  # (batch_size, num_links)


def get_link_rotation_distance(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = False,
    difference_mode: Literal["box_minus", "axis_angle"] = "axis_angle",
    masking: bool = True,
    squared: bool = False,
) -> torch.Tensor:
    """计算关注 link 旋转与目标帧参考 link 旋转之间的角度距离。"""
    # 取出机器人和参考。
    asset: Articulation = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 查找关注 link 的 body 索引。
    links = asset.find_bodies(motion_reference.cfg.link_of_interests, preserve_order=True)
    link_indices = links[0]

    if in_base_frame:
        # 当前 link 世界系四元数。
        links_rot_w = asset.data.body_link_quat_w[:, link_indices]
        # root 逆旋转，用于把 link 旋转转到当前机器人 base 坐标系。
        root_quat_w_inv = math_utils.quat_inv(asset.data.root_quat_w)
        links_quat = math_utils.quat_mul(root_quat_w_inv.unsqueeze(-2).expand(-1, len(link_indices), -1), links_rot_w)
        # 参考 link 旋转使用 base 坐标系版本。
        links_quat_ref = motion_reference.data.link_quat_b[
            motion_reference.ALL_INDICES,
            motion_reference.aiming_frame_idx,
        ]
    else:
        # 世界坐标系下直接比较当前 link 与参考 link 四元数。
        links_quat = asset.data.body_link_quat_w[:, link_indices]
        links_quat_ref = motion_reference.data.link_quat_w[
            motion_reference.ALL_INDICES,
            motion_reference.aiming_frame_idx,
        ]
    # 根据配置选择四元数误差度量。
    if difference_mode == "box_minus":
        # box_minus 输出三维旋转误差向量，对最后一维取范数。
        link_rot_diff = torch.norm(
            math_utils.quat_box_minus(links_quat.reshape(-1, 4), links_quat_ref.reshape(-1, 4)).reshape(
                -1, len(link_indices), 3
            ),
            dim=-1,
        )  # (batch_size, num_links)
    elif difference_mode == "axis_angle":
        # quat_error_magnitude 输出最小角度误差。
        link_rot_diff = math_utils.quat_error_magnitude(
            links_quat.reshape(-1, 4), links_quat_ref.reshape(-1, 4)
        ).reshape(
            -1, len(link_indices)
        )  # (batch_size, num_links)

    if masking:
        # 使用 link_rot_mask 屏蔽无效参考 link 旋转。
        link_rot_diff *= motion_reference.data.link_rot_mask[
            motion_reference.ALL_INDICES,
            motion_reference.aiming_frame_idx,
        ]
    # 只保留配置指定的 link 子集。
    link_rot_diff = link_rot_diff[:, reference_cfg.body_ids]
    if squared:
        # 返回角度误差平方。
        return torch.square(link_rot_diff)  # (batch_size, num_links)
    else:
        # 返回角度误差。
        return link_rot_diff  # (batch_size, num_links)


def matching_reference_timing(
    env: ManagerBasedEnv,
    buffer: torch.Tensor,
    motion_reference: MotionReferenceManager,
    check_at_keyframe_threshold: float,
    multiply_by_frame_interval: bool,
) -> torch.Tensor:
    """根据 reference 时序对 reward/termination buffer 做门控或缩放。

    check_at_keyframe_threshold >= 0 时，仅在距离 aiming frame 足够近的时间窗口内
    保留 buffer。multiply_by_frame_interval 用于把稀疏关键帧奖励按帧间隔缩放。
    """
    if check_at_keyframe_threshold >= 0:
        # 只有接近目标帧时 buffer 保持非零。
        buffer = buffer * (motion_reference.time_to_aiming_frame <= check_at_keyframe_threshold).float()

    if multiply_by_frame_interval:
        # 若奖励只在较稀疏帧上给，可按 frame_interval/env.step_dt 放大，保持积分尺度。
        buffer *= motion_reference.frame_interval_s / env.step_dt

    # aiming_frame_idx < 0 表示参考帧耗尽或无效，直接屏蔽。
    buffer = buffer * (motion_reference.aiming_frame_idx >= 0)

    return buffer


def motion_interpolate_bilinear(
    root_trans: torch.Tensor,
    root_quat: torch.Tensor,
    joint_pos: torch.Tensor,
    source_framerate: float,
    target_framerate: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 motion 数据从 source_framerate 插值到 target_framerate。

    位置和关节角使用线性插值，四元数使用 slerp 球面插值。
    """

    # 总时长 = (帧数 - 1) / 原始帧率；第 0 帧本身不占时间。
    time_max = (root_trans.shape[0] - 1) / source_framerate
    # 根据目标帧率估计输出帧数。
    # NOTE: 不要删除 frame_idx 裁剪，因为浮点误差可能让索引超过最后一帧。
    num_frames_ = np.ceil(time_max * target_framerate)
    # 目标帧对应到源帧的连续浮点索引。
    frame_idx = (
        torch.arange(num_frames_).to(dtype=torch.float, device=root_trans.device) / target_framerate * source_framerate
    )
    # 确保索引不超过源数据最后一帧。
    frame_idx = frame_idx[frame_idx <= (root_trans.shape[0] - 1)]

    # 前后相邻源帧索引。
    front_frame_idx = frame_idx.floor().long()
    back_frame_idx = frame_idx.ceil().long()
    # 插值比例，0 表示完全取 front，1 表示完全取 back。
    ratio = frame_idx - front_frame_idx.float()
    # root 平移线性插值。
    _root_trans = (
        ratio.unsqueeze(-1) * root_trans[back_frame_idx] + (1 - ratio).unsqueeze(-1) * root_trans[front_frame_idx]
    )
    # root 四元数球面插值，避免线性插值破坏单位四元数。
    _root_quat = quat_slerp_batch(
        root_quat[front_frame_idx],
        root_quat[back_frame_idx],
        ratio,
    )
    # 关节位置线性插值。
    _joint_pos = (
        ratio.unsqueeze(-1) * joint_pos[back_frame_idx] + (1 - ratio).unsqueeze(-1) * joint_pos[front_frame_idx]
    )

    return _root_trans, _root_quat, _joint_pos


def estimate_velocity(
    positions: torch.Tensor,  # (batch_size, num_frames, data_dim)
    dt: float,
    estimation_type: Literal["frontward", "backward", "frontbackward"] = "frontbackward",
):
    """用相邻帧位置差分估计线速度或关节速度。

    Estimate the linear / joint velocity of the robot by using the position difference between two frames.
    Args:
        positions: the position data to be estimated, shape (batch_size, num_frames, data_dim)
        dt: the time interval between two frames
        estimation_type: the type of estimation, can be "frontward", "backward" or "frontbackward"
            - "frontward": estimate the velocity by using the position difference between the current frame and the next frame
            - "backward": estimate the velocity by using the position difference between the current frame and the previous frame
            - "frontbackward": estimate the velocity by using the position difference between the next frame and the previous frame
    Returns:
        velocity: the estimated velocity, shape (batch_size, num_frames, data_dim)
    """
    # 输入必须是 (batch, frame, dim)，便于沿 frame 维做 roll。
    assert len(positions.shape) == 3, "The position data must be in shape (batch_size, num_frames, data_dim)."
    if estimation_type == "frontward":
        # 前向差分：v_t = (p_{t+1} - p_t) / dt。
        next_frame = torch.roll(positions, -1, dims=1)
        # 最后一帧没有下一帧，用自身代替，使速度为 0。
        next_frame[:, -1] = positions[:, -1]
        prev_frame = positions
        velocity = (next_frame - prev_frame) / dt
    elif estimation_type == "backward":
        # 后向差分：v_t = (p_t - p_{t-1}) / dt。
        prev_frame = torch.roll(positions, 1, dims=1)
        # 第一帧没有上一帧，用自身代替，使速度为 0。
        prev_frame[:, 0] = positions[:, 0]
        next_frame = positions
        velocity = (next_frame - prev_frame) / dt
    elif estimation_type == "frontbackward":
        # 中心差分：v_t = (p_{t+1} - p_{t-1}) / (2dt)，通常更平滑。
        prev_frame = torch.roll(positions, 1, dims=1)
        prev_frame[:, 0] = positions[:, 0]
        next_frame = torch.roll(positions, -1, dims=1)
        next_frame[:, -1] = positions[:, -1]
        velocity = (next_frame - prev_frame) / (2 * dt)
    else:
        raise ValueError(f"Unknown estimation type: {estimation_type}.")

    return velocity


def estimate_angular_velocity(
    quaternions: torch.Tensor,  # (batch_size, num_frames, 4)
    dt: float,
    estimation_type: Literal["frontward", "backward", "frontbackward"] = "frontbackward",
):
    """用相邻帧四元数差分估计角速度。

    Estimate the angular velocity of the robot by using the quaternion difference between two frames.
    Args:
        quaternions: the quaternion data to be estimated, shape (batch_size, num_frames, 4)
        dt: the time interval between two frames
        estimation_type: the type of estimation, can be "frontward", "backward" or "frontbackward"
            - "frontward": estimate the angular velocity by using the quaternion difference between the current frame and the next frame
            - "backward": estimate the angular velocity by using the quaternion difference between the current frame and the previous frame
            - "frontbackward": estimate the angular velocity by using the quaternion difference between the next frame and the previous frame
    Returns:
        angular_velocity: the estimated angular velocity, shape (batch_size, num_frames, 3)
    """
    # 四元数最后一维必须是 4。
    assert quaternions.shape[-1] == 4, "The last dimension of the quaternion data must be 4."
    # 输入必须是 (batch, frame, quat)。
    assert len(quaternions.shape) == 3, "The quaternion data must be in shape (batch_size, num_frames, 4)."
    if estimation_type == "frontward":
        # 前向差分：用当前帧到下一帧的旋转差估计角速度。
        next_frame = torch.roll(quaternions, -1, dims=1)
        next_frame[:, -1] = quaternions[:, -1]
        prev_frame = quaternions
        angular_velocity = quat_angular_velocity(
            prev_frame.reshape(-1, 4),
            next_frame.reshape(-1, 4),
            dt,
        ).reshape(-1, quaternions.shape[1], 3)
    elif estimation_type == "backward":
        # 后向差分：用上一帧到当前帧的旋转差估计角速度。
        prev_frame = torch.roll(quaternions, 1, dims=1)
        prev_frame[:, 0] = quaternions[:, 0]
        next_frame = quaternions
        angular_velocity = quat_angular_velocity(
            prev_frame.reshape(-1, 4),
            next_frame.reshape(-1, 4),
            dt,
        ).reshape(-1, quaternions.shape[1], 3)
    elif estimation_type == "frontbackward":
        # 中心差分：用上一帧到下一帧的旋转差，时间间隔是 2dt。
        prev_frame = torch.roll(quaternions, 1, dims=1)
        prev_frame[:, 0] = quaternions[:, 0]
        next_frame = torch.roll(quaternions, -1, dims=1)
        next_frame[:, -1] = quaternions[:, -1]
        angular_velocity = quat_angular_velocity(
            prev_frame.reshape(-1, 4),
            next_frame.reshape(-1, 4),
            2 * dt,
        ).reshape(-1, quaternions.shape[1], 3)
    else:
        raise ValueError(f"Unknown estimation type: {estimation_type}.")

    return angular_velocity
