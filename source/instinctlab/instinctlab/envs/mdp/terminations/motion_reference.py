"""基于 MotionReference 的终止条件。

这些函数用于 imitation / motion tracking 任务：如果机器人状态已经明显偏离
参考运动，则提前终止 episode，避免训练继续收集无意义或危险的数据。

通用逻辑：
1. 读取 robot 当前状态和 motion reference 目标帧。
2. 计算位置、关节、link、旋转或重力投影误差。
3. 可选只在 keyframe 附近检查，避免非关键帧过度严格。
4. 误差超过阈值时返回 True，表示该环境需要终止。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

import instinctlab.motion_reference.utils as motion_reference_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

    from instinctlab.motion_reference import MotionReferenceManager


def pos_far_from_ref(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    distance_threshold: float = 0.5,
    check_at_keyframe_threshold: float = 0.01,
    print_reason: bool = False,
    height_only: bool = False,
) -> torch.Tensor:
    """检测 base 位置是否偏离参考位置过远。

    可选择只检查高度 z 方向；常用于机器人摔倒或轨迹脱离时提前终止。

    Args:
        env: The environment object.
        distance_threshold: The distance threshold.
        check_at_keyframe: only check when the time is close to the keyframe.
        height_only: only check the height (z-axis) difference.

    Returns:
        True if the position is far from the reference position, False otherwise.
    """
    # 计算机器人 base 与目标帧参考 base 的距离。
    # masking=True 表示参考中无效的位置维度不会参与距离。
    # return_diff=height_only 时返回 xyz 差值，方便只取 z 轴。
    distance = motion_reference_utils.get_base_position_distance(
        env,
        asset_cfg,
        reference_cfg,
        masking=True,
        squared=False,
        return_diff=height_only,
    )
    if height_only:
        # 只检查高度误差时，取 z 轴差值绝对值。
        distance = distance[..., 2].abs()  # only check z-axis
    # 根据 time_to_aiming_frame 做关键帧门控；非检查时刻的 distance 会被置零。
    distance = motion_reference_utils.matching_reference_timing(
        env,
        distance,
        env.scene[reference_cfg.name],
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=False,
    )

    # 距离超过阈值则该环境触发终止。
    return_ = distance > distance_threshold
    if print_reason and return_.any():
        # 打印触发环境当前对应的 motion 标识，便于定位哪段数据难跟踪。
        motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
        env_ids = torch.where(return_)[0]
        motion_identifiers = motion_reference.get_current_motion_identifiers(env_ids=env_ids)
        print(f"pos_far_from_ref: {return_.sum()} at {motion_identifiers}")
    return return_


class joint_pos_far_from_ref(ManagerTermBase):
    """检测关节位置是否偏离参考过远的有状态终止项。

    使用类形式是为了在初始化时把 exclude_joint_names 转成关节索引，避免每步重复查找。
    """

    def __init__(self, cfg, env):
        # 初始化 ManagerTermBase，并缓存排除关节索引。
        super().__init__(cfg, env)
        self.exclude_joint_indices = []
        if cfg.params.get("exclude_joint_names", []):
            # 从机器人资产中按名称查找需要排除的关节。
            robot_asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
            for joint_name in cfg.params["exclude_joint_names"]:
                # find_joints 返回匹配索引列表，累加到 exclude_joint_indices。
                self.exclude_joint_indices += robot_asset.find_joints(joint_name)[0]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
        difference_threshold: float = 0.5,
        check_at_keyframe_threshold: float = 0.01,
        exclude_joint_names=[],  # list of joint names to exclude
        print_reason: bool = False,
    ) -> torch.Tensor:
        """检测最大关节位置误差是否超过阈值。"""
        # 计算当前关节位置与目标帧参考关节位置的差值。
        difference_ = motion_reference_utils.get_joint_position_difference(
            env,
            asset_cfg,
            reference_cfg,
            masking=True,
        )

        # 将不希望参与终止判断的关节误差置零。
        if self.exclude_joint_indices:
            difference_[:, self.exclude_joint_indices] = 0.0

        # 每个环境取所有关节中的最大绝对误差，再按关键帧时序门控。
        difference = motion_reference_utils.matching_reference_timing(
            env,
            torch.abs(difference_).max(-1).values,
            env.scene[reference_cfg.name],
            check_at_keyframe_threshold=check_at_keyframe_threshold,
            multiply_by_frame_interval=False,
        )
        # 最大关节误差超过阈值则终止。
        return_ = torch.abs(difference) > difference_threshold
        if print_reason and return_.any():
            # 打印触发数量、最大误差和最大误差所在扁平索引，便于调试。
            print(
                "joint_pos_far_from_ref: ",
                return_.sum(),
                "max diff: ",
                torch.abs(difference_).max(),
                "at joint:",
                difference_.argmax(),
            )
        return return_


def link_pos_far_from_ref(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    distance_threshold: float = 0.5,
    in_base_frame: bool = False,
    check_at_keyframe_threshold: float = 0.01,
    height_only: bool = False,  # recommend using with `in_base_frame=False`
    print_reason: bool = False,
) -> torch.Tensor:
    """检测关注 link 的位置是否偏离参考过远。"""
    # 计算每个关注 link 的位置距离；可选择 base 坐标系或世界坐标系。
    distance = motion_reference_utils.get_link_position_distance(
        env,
        asset_cfg,
        reference_cfg,
        masking=True,
        squared=False,
        in_base_frame=in_base_frame,
        return_diff=height_only,
    )  # (batch_size, num_links)
    if height_only:
        # 只检查高度时取 z 轴误差；通常建议世界系下使用。
        distance = distance[..., 2].abs()  # only check z-axis
    # 对所有 link 取最大误差，任何 link 偏得太远都可以触发终止。
    distance = distance.max(-1).values
    # 按关键帧时序门控。
    distance = motion_reference_utils.matching_reference_timing(
        env,
        distance,
        env.scene[reference_cfg.name],
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=False,
    )

    # 最大 link 距离超过阈值则终止。
    return_ = distance > distance_threshold
    if print_reason and return_.any():
        # 打印触发环境对应的 motion 标识。
        motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
        env_ids = torch.where(return_)[0]
        motion_identifiers = motion_reference.get_current_motion_identifiers(env_ids=env_ids)
        print(f"link_pos_far_from_ref: {return_.sum()} at {motion_identifiers}")
    return return_


def rot_far_from_ref(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    rot_axis_threshold: float = 1.5714 / 2,
    check_at_keyframe_threshold: float = 0.01,
    print_reason: bool = False,
) -> torch.Tensor:
    """检测 base 旋转是否偏离参考旋转过远。

    使用四元数相对旋转转轴角后的范数作为角度误差。

    Args:
        env: The environment object.
        rot_axis_threshold: difference threshold in terms of the rotation axis norm.
        check_at_keyframe: only check when the timt is close to the keyframe.

    Returns:
        True if the rotation is far from the reference rotation, False otherwise.
    """
    # 取出机器人和 motion reference。
    robot: Articulation = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 当前机器人 root 四元数，shape: (num_envs, 4)。
    rot = robot.data.root_state_w[:, 3:7]  # shape: [N, 4]
    # 参考 base 四元数序列，shape: (num_envs, num_frames, 4)。
    ref_rot = motion_reference.data.base_quat_w  # shape: [N, n_frames, 4]
    # 取每个环境当前 aiming_frame_idx 指向的目标帧。
    ref_rot = ref_rot[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    # 相对旋转 = ref^-1 * current，表示从参考旋到当前需要的旋转。
    rot_diff = math_utils.quat_mul(math_utils.quat_inv(ref_rot), rot)  # shape: [N, 4]
    # 转成轴角向量，向量范数就是旋转角度大小。
    rot_diff_axis = math_utils.axis_angle_from_quat(rot_diff)  # shape: [N, 3]
    rot_diff_norm = torch.norm(rot_diff_axis, dim=-1)  # shape: [N,]

    if check_at_keyframe_threshold >= 0:
        # 只在接近目标关键帧时检查旋转偏差；其他时刻误差乘 0。
        near_keyframe = (motion_reference.time_to_aiming_frame <= check_at_keyframe_threshold).float()
        rot_diff_norm = rot_diff_norm * near_keyframe

    # 角度误差超过阈值则终止。
    return_ = rot_diff_norm > rot_axis_threshold
    if print_reason and return_.any():
        print("rot_far_from_ref: ", return_.sum())
    return return_


def projected_gravity_far_from_ref(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    projected_gravity_threshold: float = 0.5,
    check_at_keyframe_threshold: float = 0.01,
    z_only: bool = True,
    print_reason: bool = False,
) -> torch.Tensor:
    """检测投影重力是否偏离参考过远。

    投影重力主要反映 roll/pitch 姿态，适合检测机器人是否严重倾倒。
    """

    # 取出机器人和 motion reference。
    robot: Articulation = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 当前机器人 root 四元数。
    rot = robot.data.root_state_w[:, 3:7]  # shape: [N, 4]
    # 目标帧参考 root 四元数。
    ref_rot = motion_reference.data.base_quat_w  # shape: [N, n_frames, 4]
    ref_rot = ref_rot[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    # 把世界重力方向投影到当前机器人 base 坐标系。
    pg = math_utils.quat_apply_inverse(rot, robot.data.GRAVITY_VEC_W)
    # 把世界重力方向投影到参考 base 坐标系。
    ref_pg = math_utils.quat_apply_inverse(ref_rot, robot.data.GRAVITY_VEC_W)

    if z_only:
        # 只比较 z 分量，通常足以判断 upright 程度。
        diff = (pg[:, 2] - ref_pg[:, 2]).abs()
    else:
        # 比较完整 3D 投影重力向量差。
        diff = torch.norm(pg - ref_pg, dim=-1)

    if check_at_keyframe_threshold >= 0:
        # 只在接近关键帧时启用检查。
        near_keyframe = (motion_reference.time_to_aiming_frame <= check_at_keyframe_threshold).float()
        diff = diff * near_keyframe

    # 投影重力差超过阈值则终止。
    return_ = diff > projected_gravity_threshold
    if print_reason and return_.any():
        # 打印触发环境和当前 motion 标识。
        env_ids = torch.where(return_)[0]
        motion_identifiers = motion_reference.get_current_motion_identifiers(env_ids=env_ids)
        print(f"projected_gravity_far_from_ref: {return_.sum()} at {motion_identifiers}")
    return return_
