"""基于 MotionReferenceManager 的奖励函数。

本文件里的 reward 直接读取 ``env.scene["motion_reference"]`` 中的参考运动，
用于模仿学习、运动跟踪和关键帧跟踪。阅读时可以按下面几类理解：

1. tracking 系列：
   使用 ``motion_reference.data`` 和 ``aiming_frame_idx``，只跟踪当前目标帧。
   常见参数 ``check_at_keyframe_threshold`` 会控制奖励只在关键帧附近生效。

2. imitation 系列：
   使用 ``motion_reference.reference_frame`` 的第 0 帧，几乎每个环境步都鼓励
   当前机器人状态贴近参考状态。

3. gauss / square / neg_log：
   - gauss: ``exp(-error^2 / sigma^2)``，误差小则接近 1。
   - square: 直接返回平方误差，通常配负权重作为惩罚。
   - neg_log: ``-log(error + eps)``，小误差区域奖励更陡。

4. combine_method:
   - prod: 先把误差求和再进指数，等价于所有通道共同决定一个高斯奖励。
   - sum: 每个通道先各自算奖励，再求和。
   - mean_prod: prod 的均值版本，减少通道数量对尺度的影响。

中文注释重点解释张量形状、坐标系、mask 和 reward 数学含义，便于逐行学习。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

import instinctlab.motion_reference.utils as motion_reference_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject

    from instinctlab.motion_reference import MotionReferenceManager

# Reward functions
# 下面函数的返回值都是形状为 (num_envs,) 的张量，IsaacLab 会再乘以配置里的 weight。


def base_position_tracking_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
    tracking_torlerance: float = 0.0,
    tracking_sigma: float = 0.2,
) -> torch.Tensor:
    """用高斯核奖励机器人 base 位置跟踪目标帧参考位置。

    误差越小奖励越接近 1；超出 ``tracking_torlerance`` 的部分才会被惩罚。

    Reward for tracking the base position of the robot to the reference position.
    In exponential gaussian form.

    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        check_at_keyframe_threshold: Whether to check the base position at keyframe. Default is False.
            Only be non-zero when the reference is a keyframe.
        multiply_by_frame_interval: Whether to multiply the reward by the frame interval.
            Default is False.
    """
    # 取出 motion reference；后面 matching_reference_timing 需要用到目标帧时间信息。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    # 计算当前 robot base 与目标帧参考 base 的欧氏距离。
    distance = motion_reference_utils.get_base_position_distance(
        env,
        asset_cfg,
        reference_cfg,
        squared=False,
    )
    if tracking_torlerance > 0:
        # 容忍区间内的误差视为 0，减少过度精确跟踪带来的震荡。
        distance = torch.clamp(distance - tracking_torlerance, min=0)
    # 高斯核使用平方距离。
    distance = torch.square(distance)

    # exp(-d^2 / sigma^2)：sigma 越大，奖励对误差越宽容。
    rewards = torch.exp(-distance / (tracking_sigma * tracking_sigma))

    # 根据关键帧时序和帧间隔设置，对奖励做时间门控/缩放。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    return rewards


def base_position_tracking_neg_log(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
    tracking_torlerance: float = 1e-3,
) -> torch.Tensor:
    """用负对数形式奖励 base 位置靠近目标帧参考位置。

    ``-log(error + tolerance)`` 在误差很小时增长更快，常用于强调精确贴近。

    Reward for tracking the base position of the robot to the reference position.
    In negative log form.

    Args:
        tracking_torlerance: The tolerance for tracking the base position, which also prevents
            the reward from becoming infinite.
    """
    # 取出参考管理器和当前目标帧距离。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    distance = motion_reference_utils.get_base_position_distance(
        env,
        asset_cfg,
        reference_cfg,
        squared=False,
    )
    if tracking_torlerance > 0:
        # 先扣除容忍半径，容忍范围内认为没有距离误差。
        distance = torch.clamp(distance - tracking_torlerance, min=0)
    distance = torch.square(distance)

    # 加 tracking_torlerance 避免 log(0)，同时控制最大值。
    rewards = -torch.log(distance + tracking_torlerance)

    # 只在目标帧有效/关键帧窗口内保留奖励。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    return rewards


def base_position_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    std: float = 0.1,
):
    """每一步模仿参考 base 世界位置的高斯奖励。"""
    # reference_frame[:, 0] 表示当前参考帧，不使用 aiming_frame_idx。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    # 取出机器人 articulation，用于读取当前 root 世界位置。
    robot: Articulation = env.scene[asset_cfg.name]
    # 参考 base 世界位置。
    base_pos_ref = motion_reference.reference_frame.base_pos_w[:, 0]  # (batch_size, 3)
    # 机器人当前 base 世界位置。
    base_pos = robot.data.root_pos_w  # (batch_size, 3)
    # 三维位置差。
    base_pos_diff = base_pos - base_pos_ref  # (batch_size, 3)
    # 对 xyz 平方和后进入高斯核。
    rewards = torch.exp(-torch.sum(torch.square(base_pos_diff), dim=-1) / (std * std))  # (batch_size,)
    # 参考帧无效时，该奖励置零。
    rewards *= motion_reference.reference_frame.validity[:, 0]  # (batch_size,)
    return rewards


class base_position_offset_imitation_gauss(ManagerTermBase):
    """基于位移增量的 base 位置模仿奖励。

    与直接比较绝对位置不同，这里在 motion reference 每次刷新时记录 robot/reference
    的“marker”位置，之后比较两者从 marker 出发的位移增量。这样可以鼓励机器人
    复现参考运动的局部移动趋势，而不是绝对站在同一个世界坐标点。

    Reward for base position offset imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the base position offset of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # ManagerTermBase 可以保存跨步状态，这里用于保存 marker。
        super().__init__(cfg, env)

        # 从 reward 配置参数中读取机器人和 motion reference 名称。
        self.asset_cfg = self.cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset = self._env.scene[self.asset_cfg.name]
        self.reference_cfg = self.cfg.params.get("reference_cfg", SceneEntityCfg("motion_reference"))
        self.motion_reference: MotionReferenceManager = self._env.scene[self.reference_cfg.name]
        # marker 初始为 NaN；第一次 reference 更新时 refresh_markers 会写入有效值。
        self.asset_position_marker = torch.ones_like(self.asset.data.root_pos_w) * torch.nan  # (batch_size, 3)
        self.asset_quat_marker = torch.ones_like(self.asset.data.root_quat_w) * torch.nan  # (batch_size, 4)
        self.reference_position_marker = (
            torch.ones_like(self.motion_reference.reference_frame.base_pos_w[:, 0]) * torch.nan
        )  # (batch_size, 3)
        self.reference_quat_marker = (
            torch.ones_like(self.motion_reference.reference_frame.base_quat_w[:, 0]) * torch.nan
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
        std: float = 0.1,
        in_base_frame: bool = True,
    ):
        # 每次调用先检查 motion reference 是否刚刷新，若刷新则更新 marker。
        self.refresh_markers()
        # 计算 robot 和 reference 从各自 marker 出发的位移增量。
        asset_pos_offset, reference_pos_offset = self.compute_base_position_offset(in_base_frame=in_base_frame)

        # 比较两个增量是否一致。
        pos_offset_diff = asset_pos_offset - reference_pos_offset  # (batch_size, 3)
        # 高斯奖励：增量误差越小越接近 1。
        rewards = torch.exp(-torch.sum(torch.square(pos_offset_diff), dim=-1) / (std * std))
        # marker 尚未初始化时可能产生 NaN，这里安全置零。
        rewards[torch.isnan(rewards)] = 0.0  # Handle NaN values
        return rewards

    def compute_base_position_offset(self, in_base_frame: bool):
        """计算 robot/reference 相对各自 marker 的位移增量。"""
        # 当前 robot 位置减去 marker 位置，得到 robot 自 marker 后的位移。
        asset_pos_offset = self.asset.data.root_pos_w - self.asset_position_marker  # (batch_size, 3)
        # 当前参考位置减去参考 marker，得到参考运动同一时间段内的位移。
        reference_pos_offset = (
            self.motion_reference.reference_frame.base_pos_w[:, 0] - self.reference_position_marker
        )  # (batch_size, 3)
        if in_base_frame:
            # 若使用 base 坐标系，则把位移向量旋转到 marker 时刻的局部坐标系中。
            asset_pos_offset = math_utils.quat_apply_inverse(
                self.asset_quat_marker,
                asset_pos_offset,
            )  # (batch_size, 3)
            reference_pos_offset = math_utils.quat_apply_inverse(
                self.reference_quat_marker,
                reference_pos_offset,
            )  # (batch_size, 3)
        return asset_pos_offset, reference_pos_offset

    def refresh_markers(self):
        """在 motion reference 刚更新时刷新 robot/reference 的 marker 状态。"""
        # time_passed_from_update 小于一个 env step 表示该环境的 reference 刚刷新。
        landmarker_refresh_mask = self.motion_reference.time_passed_from_update < self._env.step_dt  # (batch_size, 1)
        # 记录刷新瞬间 robot 的位置和姿态。
        self.asset_position_marker[landmarker_refresh_mask] = self.asset.data.root_pos_w[landmarker_refresh_mask]
        self.asset_quat_marker[landmarker_refresh_mask] = self.asset.data.root_quat_w[landmarker_refresh_mask]
        self.reference_position_marker[landmarker_refresh_mask] = self.motion_reference.reference_frame.base_pos_w[
            landmarker_refresh_mask
        ][:, 0]
        self.reference_quat_marker[landmarker_refresh_mask] = self.motion_reference.reference_frame.base_quat_w[
            landmarker_refresh_mask
        ][:, 0]


class base_position_offset_imitation_square(base_position_offset_imitation_gauss):
    """基于位移增量的平方误差惩罚。

    继承 marker 刷新和 offset 计算逻辑，只把输出从高斯奖励改为平方误差。

    Reward for base position offset imitation using a square error.
    This reward is designed to encourage the agent to match the base position offset of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
    """

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
        std: float = 0.1,
        in_base_frame: bool = True,
    ):
        # 复用父类 marker 逻辑。
        self.refresh_markers()
        # 得到 robot/reference 的位移增量。
        asset_pos_offset, reference_pos_offset = self.compute_base_position_offset(in_base_frame=in_base_frame)
        # 增量差。
        pos_offset_diff = asset_pos_offset - reference_pos_offset  # (batch_size, 3)
        # 平方误差通常配负 reward weight 使用。
        rewards = torch.sum(torch.square(pos_offset_diff), dim=-1)  # (batch_size,)
        rewards[torch.isnan(rewards)] = 0.0  # Handle NaN values
        return rewards


def base_velocity_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    std: float = 0.5,
    in_base_frame: bool = True,
):
    """每一步模仿参考 base 线速度的高斯奖励。

    可以选择在 base 局部坐标系中比较速度，减少全局朝向对奖励的影响。

    Reward for base velocity imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the base velocity of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
    """
    # 取出参考与机器人状态。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    # 参考世界系线速度。
    base_vel_ref_w = motion_reference.reference_frame.base_lin_vel_w[:, 0]  # (batch_size, 6)
    if in_base_frame:
        # 用参考 base 姿态把参考世界速度转到参考 base 坐标系。
        root_quat_w = motion_reference.reference_frame.base_quat_w[:, 0]  # (batch_size, 4)
        base_vel_ref = math_utils.quat_apply_inverse(
            root_quat_w,
            base_vel_ref_w,
        )
        # 机器人当前 base 局部线速度。
        base_vel = asset.data.root_lin_vel_b  # (batch_size, 3)
    else:
        # 直接在世界坐标系中比较速度。
        base_vel_ref = base_vel_ref_w
        base_vel = asset.data.root_lin_vel_w  # (batch_size, 3)
    # 速度误差。
    base_vel_diff = base_vel - base_vel_ref  # (batch_size, 3)

    # 高斯核奖励。
    rewards = torch.exp(-torch.sum(torch.square(base_vel_diff), dim=-1) / (std * std))

    return rewards


def base_velocity_imitation_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = True,
):
    """每一步模仿参考 base 线速度的平方误差。

    Reward for base velocity imitation using a square error.
    This reward is designed to encourage the agent to match the base velocity of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
    """
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    if in_base_frame:
        base_vel_ref = math_utils.quat_apply_inverse(
            motion_reference.reference_frame.base_quat_w[:, 0],
            motion_reference.reference_frame.base_lin_vel_w[:, 0],  # (batch_size, 3)
        )
        base_vel = asset.data.root_lin_vel_b  # (batch_size, 3)
    else:
        base_vel_ref = motion_reference.reference_frame.base_lin_vel_w[:, 0]  # (batch_size, 3)
        base_vel = asset.data.root_lin_vel_w  # (batch_size, 3)
    base_vel_diff = base_vel - base_vel_ref  # (batch_size, 3)

    rewards = torch.sum(torch.square(base_vel_diff), dim=-1)  # (batch_size,)

    return rewards


def base_rot_tracking_cos(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
) -> torch.Tensor:
    """用朝向余弦衡量 base 旋转跟踪质量。

    这里把当前姿态到参考姿态的相对旋转作用到 x 轴上，取投影后的 x 分量；
    越接近 1 表示朝向越一致。
    """
    # 取出机器人和 motion reference。
    asset: RigidObject = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 当前机器人 root 四元数。
    quat = asset.data.root_state_w[:, 3:7]
    # 目标帧参考 root 四元数。
    quat_ref = motion_reference.data.base_quat_w[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    # 计算从当前姿态旋转到参考姿态的相对四元数。
    quat_diff = math_utils.quat_mul(quat_ref, math_utils.quat_conjugate(quat))
    # 用机器人前向 x 轴作为比较向量。
    vec = torch.zeros_like(quat_ref[:, :3])  # (num_envs, 3)
    vec[:, 0] = 1
    # 将 x 轴经过相对旋转，观察它在 x 方向上的投影。
    proj_vec = math_utils.quat_apply(quat_diff, vec)
    rewards = proj_vec[:, 0]  # (num_envs, 3)

    # 按 reference 时序门控奖励。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    return rewards


def base_rot_tracking_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
    tracking_torlerance: float = 0.0,
    tracking_sigma: float = 0.3,
):
    """用高斯核奖励 base 旋转跟踪目标帧参考旋转。"""
    # 取出机器人和 motion reference。
    asset: RigidObject = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 当前与目标帧参考四元数。
    quat = asset.data.root_state_w[:, 3:7]
    quat_ref = motion_reference.data.base_quat_w[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]

    # quat_error_magnitude 返回两个四元数之间的最小旋转角误差。
    angle = math_utils.quat_error_magnitude(quat_ref.reshape(-1, 4), quat.reshape(-1, 4))  # (batch_size,)
    if tracking_torlerance > 0:
        # 小于容忍角度的误差不惩罚。
        angle = torch.clamp(angle - tracking_torlerance, min=0)
    # 高斯核使用角度平方。
    angle_square = torch.square(angle)
    rewards = torch.exp(-angle_square / (tracking_sigma * tracking_sigma))

    # 只在目标参考帧有效时保留奖励。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    return rewards


def base_rot_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    difference_type: Literal["axis_angle", "box_minus"] = "axis_angle",
    std: float = 0.3,
):
    """每一步模仿参考 base 旋转的高斯奖励。

    支持两种旋转差计算方式：axis_angle 和 box_minus。

    Reward for base rotation imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the base rotation of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
    """
    # 读取参考帧和机器人当前四元数。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    quat_ref = motion_reference.reference_frame.base_quat_w[:, 0]  # (batch_size, 4)
    quat = asset.data.root_quat_w  # (batch_size, 4)
    if difference_type == "axis_angle":
        # 相对旋转 = 参考姿态 * 当前姿态的共轭。
        quat_diff = math_utils.quat_mul(quat_ref, math_utils.quat_conjugate(quat))  # (batch_size, 4)
        # 转为轴角向量，范数就是旋转角误差。
        axisang = math_utils.axis_angle_from_quat(quat_diff)  # (batch_size, 3)
        rot_error = torch.norm(axisang, dim=-1)  # (batch_size,)
    elif difference_type == "box_minus":
        # box_minus 是 IsaacLab 提供的四元数差分形式。
        quat_box_minus = math_utils.quat_box_minus(quat_ref, quat)
        rot_error = torch.norm(quat_box_minus, dim=-1)  # (batch_size,)
    else:
        raise ValueError(f"Unsupported difference method: {difference_type}.")

    # 旋转误差进入高斯核。
    rewards = torch.exp(-torch.square(rot_error) / (std * std))

    return rewards


def base_rot_imitation_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    difference_type: Literal["axis_angle", "box_minus"] = "axis_angle",
):
    """每一步模仿参考 base 旋转的平方误差。

    Reward for base rotation imitation using a square error.
    This reward is designed to encourage the agent to match the base rotation of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
    """
    # 读取参考和当前 root 旋转。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    quat_ref = motion_reference.reference_frame.base_quat_w[:, 0]  # (batch_size, 4)
    quat = asset.data.root_quat_w  # (batch_size, 4)
    if difference_type == "axis_angle":
        # 直接计算最小角度误差。
        rot_error = math_utils.quat_error_magnitude(quat_ref.reshape(-1, 4), quat.reshape(-1, 4))
    elif difference_type == "box_minus":
        # box_minus 输出旋转误差向量，范数作为误差大小。
        quat_box_minus = math_utils.quat_box_minus(quat_ref, quat)
        rot_error = torch.norm(quat_box_minus, dim=-1)  # (batch_size,)
    else:
        raise ValueError(f"Unsupported difference method: {difference_type}.")

    # 平方误差通常配负权重。
    rewards = torch.square(rot_error)

    return rewards


def base_projected_gravity_tracking_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
    tracking_torlerance: float = 0.0,
    tracking_sigma: float = 0.2,
):
    """Reward for tracking the projected gravity of the robot to the reference projected gravity.
    In exponential gaussian form.

    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        check_at_keyframe_threshold: Whether to check the base position at keyframe. Default is False.
            Only be non-zero when the reference is a keyframe.
        multiply_by_frame_interval: Whether to multiply the reward by the frame interval.
            Default is False.
    """
    # 取出机器人与参考。
    asset: RigidObject = env.scene[asset_cfg.name]
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]

    # 当前和目标帧参考姿态。
    quat = asset.data.root_state_w[:, 3:7]
    quat_ref = motion_reference.data.base_quat_w[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]
    # 世界系重力方向。
    GRAVITY_VEC_W = asset.data.GRAVITY_VEC_W
    # 把重力方向投影到机器人当前 base 坐标系。
    projected_gravity = math_utils.quat_apply_inverse(
        quat, GRAVITY_VEC_W
    )  # (num_envs, 3), projected gravity in the robot's local frame
    # 把同一个世界重力方向投影到参考 base 坐标系。
    projected_gravity_ref = math_utils.quat_apply_inverse(
        quat_ref, GRAVITY_VEC_W
    )  # (num_envs, 3), projected gravity in the robot's local frame

    # 比较两个投影向量，主要约束 roll/pitch。
    reward = projected_gravity - projected_gravity_ref  # (num_envs, 3)
    if tracking_torlerance > 0:
        # 容忍小偏差。
        reward = torch.clamp(torch.abs(reward) - tracking_torlerance, min=0)
    # 三维投影误差平方后求和。
    reward = torch.square(reward)  # (num_envs, 3)
    rewards = torch.exp(-torch.sum(reward, dim=-1) / (tracking_sigma * tracking_sigma))
    # 按参考时序门控。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    return rewards


def joint_pos_tracking_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
):
    """目标帧关节位置跟踪的平方误差。"""
    # 取出参考，用于后续 timing mask。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    # 工具函数计算当前关节与目标帧参考关节的位置差。
    joint_pos_diff = motion_reference_utils.get_joint_position_difference(env, asset_cfg, reference_cfg)

    # 对所有选中关节平方求和。
    rewards = torch.sum(torch.square(joint_pos_diff), dim=-1)

    # 只在参考目标帧有效时保留奖励/惩罚。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    return rewards


def joint_pos_tracking_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
    normalize_by_num_joints: bool = False,
    tracking_torlerance: float = 0.0,
    tracking_sigma: float = 0.7,
    combine_method: str = "prod",
    zero_on_none_masked_on: bool = False,
):
    """Reward for joint position tracking using a Gaussian kernel.
    ### NOTE:
        - Please assign subset of joints using `reference_cfg.joint_names` instead of anything in `asset_cfg`
    Args:
        combine_method: The method to combine all joints error. Default is "prod".
            - "prod": multiply rewards for each joint's gaussian reward.
            - "sum": sum rewards for each joint's gaussian reward.
        zero_on_none_masked_on: If True, the reward will be zeroed out if the reference motion does not have a mask for
            any joint.
    """
    # 读取目标帧参考和关节位置误差。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    joint_pos_diff = motion_reference_utils.get_joint_position_difference(env, asset_cfg, reference_cfg, masking=False)
    # 单独取 mask，是为了后面根据 combine_method 控制 mask 参与方式。
    joint_pos_diff_mask = motion_reference.data.joint_pos_mask[
        motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
    ]  # (batch_size, num_joints)
    joint_pos_diff_mask = joint_pos_diff_mask[:, reference_cfg.joint_ids]  # (batch_size, num_joints_selected)
    if tracking_torlerance > 0:
        # 小误差容忍，不进入惩罚。
        joint_pos_diff = torch.clamp(torch.abs(joint_pos_diff) - tracking_torlerance, min=0)
    # 每个关节误差平方。
    joint_pos_err = torch.square(joint_pos_diff)

    if combine_method == "prod":
        # prod 模式先对关节误差加权求和，再进一次高斯核。
        joint_pos_err = torch.sum(joint_pos_err * joint_pos_diff_mask, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            # 归一化可减少关节数量对 reward 尺度的影响。
            joint_pos_err = joint_pos_err / joint_pos_diff.shape[-1]

    # 把误差转为 [0,1] 范围内的高斯奖励。
    rewards = torch.exp(-joint_pos_err / (tracking_sigma * tracking_sigma))

    if combine_method == "sum":
        # sum 模式每个关节先各自进入高斯，再把有效关节奖励求和。
        rewards = torch.sum(rewards * joint_pos_diff_mask, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            rewards = rewards / joint_pos_diff.shape[-1]

    # 按关键帧/参考时序门控。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    if zero_on_none_masked_on:
        # 若某个环境目标帧没有任何有效关节 mask，则整项奖励置零。
        rewards[joint_pos_diff_mask.any(dim=-1) == False] = 0.0
    return rewards


class joint_pos_tracking_gauss_normalized(ManagerTermBase):
    """动态归一化 sigma 的关节位置跟踪奖励。

    与固定 tracking_sigma 不同，这里用当前 batch 的关节误差方差估计每个关节的
    尺度，让不同关节的误差在高斯核里更可比。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 保留 ManagerTermBase 结构，便于未来缓存动态统计量。
        super().__init__(cfg, env)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
        check_at_keyframe_threshold: float = -1,
        multiply_by_frame_interval: bool = False,
        normalize_by_num_joints: bool = False,
        tracking_torlerance: float = 0.0,
        sigma_times: float = 1.2,
        combine_method: str = "prod",
    ):
        # 取出参考和关节误差。
        motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
        joint_pos_diff = motion_reference_utils.get_joint_position_difference(env, asset_cfg, reference_cfg)

        # 用 batch 方差作为动态 sigma^2 的基础，sigma_times 控制宽松程度。
        tracking_var = torch.var(joint_pos_diff, dim=0, keepdim=(combine_method == "sum")) * sigma_times * sigma_times

        if tracking_torlerance > 0:
            # 容忍区间内误差置零。
            joint_pos_diff = torch.clamp(torch.abs(joint_pos_diff) - tracking_torlerance, min=0)
        # 关节误差平方。
        joint_pos_err = torch.square(joint_pos_diff)

        if combine_method == "prod":
            # prod 模式先把所有关节误差合成一个标量。
            joint_pos_err = torch.sum(joint_pos_err, dim=-1)  # (batch_size,)
            if normalize_by_num_joints:
                joint_pos_err = joint_pos_err / joint_pos_diff.shape[-1]

        # 使用动态方差归一化后的高斯奖励。
        rewards = torch.exp(-joint_pos_err / tracking_var)

        rewards = motion_reference_utils.matching_reference_timing(
            env,
            rewards,
            motion_reference,
            check_at_keyframe_threshold=check_at_keyframe_threshold,
            multiply_by_frame_interval=multiply_by_frame_interval,
        )

        if combine_method == "sum":
            # sum 模式保持逐关节奖励，然后求和。
            rewards = torch.sum(rewards, dim=-1)  # (batch_size,)
            if normalize_by_num_joints:
                rewards = rewards / joint_pos_diff.shape[-1]


def joint_pos_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    std: float = 0.7,
    masked: bool = False,
    combine_method: Literal["prod", "sum", "mean_prod"] = "prod",
):
    """每一步模仿参考关节位置的高斯奖励。

    Reward for joint position imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the joint positions of the reference motion in EVERY timestep.

    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        masked: If True, only compute rewards for joints that are not masked in the reference motion.
    """
    # 取出参考和机器人状态。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    robot: Articulation = env.scene[asset_cfg.name]
    # 使用 asset_cfg.joint_ids 选择参与奖励的关节。
    joint_pos_ids = asset_cfg.joint_ids
    # 当前参考帧的关节位置。
    joint_pos_ref = motion_reference.reference_frame.joint_pos[:, 0, joint_pos_ids]  # (batch_size, num_joints_selected)
    # 机器人当前关节位置。
    joint_pos = robot.data.joint_pos[:, joint_pos_ids]  # (batch_size, num_joints_selected)
    # 逐关节位置误差。
    joint_pos_diff = joint_pos - joint_pos_ref  # (batch_size, num_joints_selected)
    # 逐关节平方误差。
    joint_pos_square = torch.square(joint_pos_diff)

    if masked:
        # 使用参考文件提供的关节 mask，只计算有效关节。
        joint_pos_mask = motion_reference.reference_frame.joint_pos_mask[:, 0, joint_pos_ids]
    else:
        # 不使用 mask 时，广播标量 1 表示所有关节有效。
        joint_pos_mask = 1

    if combine_method == "prod":
        # prod：先对有效关节平方误差求和，再计算一个高斯奖励。
        joint_pos_square = torch.sum(joint_pos_square * joint_pos_mask, dim=-1)
    elif combine_method == "mean_prod":
        # mean_prod：先平均再进高斯，减弱关节数量影响。
        joint_pos_square = torch.mean(joint_pos_square * joint_pos_mask, dim=-1)

    # 高斯奖励。
    rewards = torch.exp(-joint_pos_square / (std * std))

    if combine_method == "sum":
        # sum：每个关节各自算高斯奖励后求和。
        rewards = torch.sum(rewards * joint_pos_mask, dim=-1)

    return rewards


def joint_pos_imitation_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    masked: bool = False,
):
    """每一步模仿参考关节位置的平方误差。

    Reward for joint position imitation using a square error.
    This reward is designed to encourage the agent to match the joint positions of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        masked: If True, only compute rewards for joints that are not masked in the reference motion.
    """
    # 取出参考和机器人。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    robot: Articulation = env.scene[asset_cfg.name]
    joint_pos_ids = asset_cfg.joint_ids
    # 当前参考帧和机器人当前关节位置。
    joint_pos_ref = motion_reference.reference_frame.joint_pos[:, 0, joint_pos_ids]  # (batch_size, num_joints_selected)
    joint_pos = robot.data.joint_pos[:, joint_pos_ids]  # (batch_size, num_joints_selected)
    joint_pos_diff = joint_pos - joint_pos_ref  # (batch_size, num_joints_selected)
    if masked:
        # 无效关节误差置零。
        joint_pos_mask = motion_reference.reference_frame.joint_pos_mask[:, 0, joint_pos_ids]
        joint_pos_diff = joint_pos_diff * joint_pos_mask

    # 对选中关节平方误差求和。
    rewards = torch.sum(torch.square(joint_pos_diff), dim=-1)  # (batch_size,)

    return rewards


def joint_vel_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    std: float = 10.0,
    masked: bool = False,
    combine_method: Literal["prod", "sum", "mean_prod"] = "prod",
):
    """每一步模仿参考关节速度的高斯奖励。

    Reward for joint velocity imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the joint velocities of the reference motion in EVERY timestep.

    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        masked: If True, only compute rewards for joints that are not masked in the reference motion.
    """
    # 取出参考和机器人速度。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    robot: Articulation = env.scene[asset_cfg.name]
    joint_vel_ids = asset_cfg.joint_ids
    # 参考关节速度与当前关节速度。
    joint_vel_ref = motion_reference.reference_frame.joint_vel[:, 0, joint_vel_ids]  # (batch_size, num_joints_selected)
    joint_vel = robot.data.joint_vel[:, joint_vel_ids]  # (batch_size, num_joints_selected)
    joint_vel_diff = joint_vel - joint_vel_ref  # (batch_size, num_joints_selected)
    # 逐关节速度误差平方。
    joint_vel_square = torch.square(joint_vel_diff)  # (batch_size, num_joints_selected)
    if masked:
        # 使用速度 mask 过滤无效通道。
        joint_vel_mask = motion_reference.reference_frame.joint_vel_mask[:, 0, joint_vel_ids]
    else:
        joint_vel_mask = 1

    if combine_method == "prod":
        # prod：所有关节速度误差合成一个高斯奖励。
        joint_vel_square = torch.sum(joint_vel_square * joint_vel_mask, dim=-1)
    elif combine_method == "mean_prod":
        # (batch_size, num_joints_selected) -> (batch_size,)
        joint_vel_square = torch.mean(joint_vel_square * joint_vel_mask, dim=-1)

    # 高斯速度模仿奖励。
    rewards = torch.exp(-joint_vel_square / (std * std))

    if combine_method == "sum":
        # (batch_size, num_joints_selected) -> (batch_size,)
        rewards = torch.sum(rewards * joint_vel_mask, dim=-1)

    return rewards


def joint_vel_imitation_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    masked: bool = False,
):
    """每一步模仿参考关节速度的平方误差。

    Reward for joint velocity tracking using a square error.
    This reward is designed to encourage the agent to match the joint velocities of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        masked: If True, only compute rewards for joints that are not masked in the reference motion.
    """
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    robot: Articulation = env.scene[asset_cfg.name]
    joint_vel_ids = asset_cfg.joint_ids
    joint_vel_ref = motion_reference.reference_frame.joint_vel[:, 0, joint_vel_ids]  # (batch_size, num_joints_selected)
    joint_vel = robot.data.joint_vel[:, joint_vel_ids]  # (batch_size, num_joints_selected)
    joint_vel_diff = joint_vel - joint_vel_ref  # (batch_size, num_joints_selected)
    if masked:
        joint_vel_mask = motion_reference.reference_frame.joint_vel_mask[:, 0, joint_vel_ids]
        joint_vel_diff = joint_vel_diff * joint_vel_mask

    rewards = torch.sum(torch.square(joint_vel_diff), dim=-1)  # (batch_size,)

    return rewards


def link_pos_tracking_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = True,
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
):
    """目标帧 link 位置跟踪的平方误差。"""
    # 取出参考，后续用于 timing 门控。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    # 工具函数返回每个关注 link 的距离平方。
    link_pos_distance = motion_reference_utils.get_link_position_distance(
        env,
        asset_cfg,
        reference_cfg,
        in_base_frame=in_base_frame,
        squared=True,
    )  # (batch_size, num_links)

    # 对所有 link 求和。
    rewards = torch.sum(link_pos_distance, dim=-1)

    # 只在参考目标帧有效时保留。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    return rewards


def link_pos_tracking_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = True,
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
    normalize_by_num_links: bool = False,
    tracking_torlerance: float = 0.2,
    tracking_sigma: float = 0.7,
    combine_method: str = "prod",
    zero_on_none_masked_on: bool = False,
):
    """Reward for link position tracking using a Gaussian kernel.
    ### NOTE:
        - Please assign subset of links using `reference_cfg.body_names` instead of anything in `asset_cfg`
    Args:
        combine_method: The method to combine all links error. Default is "prod".
            - "prod": multiply rewards for each link's gaussian reward.
            - "sum": sum rewards for each link's gaussian reward.
    """
    # 取出参考和 link 位置距离。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    link_pos_distance = motion_reference_utils.get_link_position_distance(
        env,
        asset_cfg,
        reference_cfg,
        in_base_frame=in_base_frame,
        masking=False,
        squared=False,
    )  # (batch_size, num_links)
    assert len(link_pos_distance.shape) == 2
    # 读取目标帧 link 位置 mask，并按配置选择参与奖励的 link。
    link_pos_distance_mask = motion_reference.data.link_pos_mask[
        motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx
    ]  # (batch_size, num_links)
    link_pos_distance_mask = link_pos_distance_mask[:, reference_cfg.body_ids]  # (batch_size, num_links_selected)

    if tracking_torlerance > 0:
        # 小于容忍距离的 link 误差置零。
        link_pos_distance = torch.clamp(link_pos_distance - tracking_torlerance, min=0)
    # 距离平方。
    link_pos_err = torch.square(link_pos_distance)

    if combine_method == "prod":
        # prod：有效 link 的误差先合并，再计算一个高斯奖励。
        link_pos_err = torch.sum(link_pos_err * link_pos_distance_mask, dim=-1)  # (batch_size,)
        if normalize_by_num_links:
            link_pos_err = link_pos_err / link_pos_distance.shape[-1]

    # link 位置高斯奖励。
    rewards = torch.exp(-link_pos_err / (tracking_sigma * tracking_sigma))

    if combine_method == "sum":
        # sum：每个 link 的高斯奖励相加。
        rewards = torch.sum(rewards * link_pos_distance_mask, dim=-1)  # (batch_size,)
        if normalize_by_num_links:
            rewards = rewards / link_pos_distance.shape[-1]

    # 根据 keyframe/参考时序门控。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    if zero_on_none_masked_on:
        # 如果某个环境目标帧没有任何有效 link 位置，整项奖励置零。
        rewards[link_pos_distance_mask.any(dim=-1) == False] = 0.0
    return rewards


def link_rot_tracking_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = True,
    check_at_keyframe_threshold: float = -1,
    multiply_by_frame_interval: bool = False,
    normalize_by_num_links: bool = False,
    tracking_sigma: float = 0.7,
    combine_method: str = "prod",
):
    """目标帧 link 旋转跟踪的高斯奖励。

    Args:
        combine_method: The method to combine all links error. Default is "prod".
            - "prod": multiply rewards for each link's gaussian reward.
            - "sum": sum rewards for each link's gaussian reward.
    """
    # 取出参考与每个关注 link 的旋转角误差。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    link_rot_distance = motion_reference_utils.get_link_rotation_distance(
        env,
        asset_cfg,
        reference_cfg,
        in_base_frame=in_base_frame,
    )  # (batch_size, num_links)

    # 角度误差平方。
    link_rot_err = torch.square(link_rot_distance)

    if combine_method == "prod":
        # prod：先合并所有 link 旋转误差。
        link_rot_err = torch.sum(link_rot_err, dim=-1)  # (batch_size,)
        if normalize_by_num_links:
            link_rot_err = link_rot_err / link_rot_distance.shape[-1]

    # 高斯核把角度误差转为奖励。
    rewards = torch.exp(-link_rot_err / (tracking_sigma * tracking_sigma))

    if combine_method == "sum":
        # sum：每个 link 旋转奖励相加。
        rewards = torch.sum(rewards, dim=-1)  # (batch_size,)
        if normalize_by_num_links:
            rewards = rewards / link_rot_distance.shape[-1]

    # 按参考目标帧时序门控。
    rewards = motion_reference_utils.matching_reference_timing(
        env,
        rewards,
        motion_reference,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        multiply_by_frame_interval=multiply_by_frame_interval,
    )
    return rewards


def link_pos_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = True,
    in_relative_world_frame: bool = False,
    std: float = 0.1,
    masked: bool = False,
    combine_method: Literal["prod", "sum", "mean_prod"] = "prod",
):
    """每一步模仿参考 link 位置的高斯奖励。

    Reward for link position imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the link positions of the reference motion in EVERY timestep.

    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        in_base_frame: Whether to compute the link position in the base frame of the robot.
        in_relative_world_frame: Whether to compute the link position difference between the reference link pose,
            which are moved to robot's relative position.
        masked: If True, only compute rewards for links that are not masked in the reference motion.
    """
    # 取出参考和机器人 articulation。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    # 按 motion reference 中的 link_of_interests 查找机器人 body 索引。
    links = asset.find_bodies(motion_reference.cfg.link_of_interests, preserve_order=True)
    link_indices = links[0]
    # 当前 link 世界坐标位置。
    links_pos_w = asset.data.body_link_pos_w[:, link_indices]  # (batch_size, num_links, 3)
    if in_base_frame:
        # 在机器人 base 坐标系下比较 link 相对位置。
        root_pos_w = asset.data.root_pos_w
        root_quat_w = asset.data.root_quat_w
        root_pos_w_inv, root_quat_w_inv = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w)
        links_pos = math_utils.transform_points(
            links_pos_w,
            root_pos_w_inv,
            root_quat_w_inv,
        )
        link_pos_ref = motion_reference.reference_frame.link_pos_b[:, 0]
    elif in_relative_world_frame:
        # 在“相对世界系”中比较：参考 link 已平移到机器人当前相对位置。
        links_pos = links_pos_w
        link_pos_ref = motion_reference.reference_link_pos_relative_w
    else:
        # 直接在世界坐标系下比较 link 绝对位置。
        links_pos = links_pos_w
        link_pos_ref = motion_reference.reference_frame.link_pos_w[:, 0]

    # 每个 link 的三维位置误差。
    link_pos_diff = links_pos - link_pos_ref  # (batch_size, num_links, 3)
    # 每个 link 的平方距离。
    link_pos_square = torch.sum(torch.square(link_pos_diff), dim=-1)  # (batch_size, num_links)
    if masked:
        # 使用参考 link 位置 mask 过滤无效 link。
        link_mask = motion_reference.reference_frame.link_pos_mask[:, 0, reference_cfg.body_ids]
    else:
        link_mask = 1

    # 从所有关注 link 中选择 reward 配置指定的子集。
    link_pos_square = link_pos_square[:, reference_cfg.body_ids]  # (batch_size, num_links_selected)

    if combine_method == "prod":
        # prod：先合并有效 link 误差，再计算高斯奖励。
        link_pos_square = torch.sum(link_pos_square * link_mask, dim=-1)
    if combine_method == "mean_prod":
        # mean_prod：用平均误差降低 link 数量影响。
        link_pos_square = torch.mean(link_pos_square * link_mask, dim=-1)

    # link 位置高斯奖励。
    rewards = torch.exp(-link_pos_square / (std * std))

    if combine_method == "sum":
        # sum：每个 link 各自算奖励后求和。
        rewards = torch.sum(rewards * link_mask, dim=-1)

    return rewards


def link_pos_imitation_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = True,
    masked: bool = False,
):
    """每一步模仿参考 link 位置的平方误差。

    Reward for link position imitation using a square error.
    This reward is designed to encourage the agent to match the link positions of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        in_base_frame: Whether to compute the link position in the base frame of the robot.
        masked: If True, only compute rewards for links that are not masked in the reference motion.
    """
    # 取出参考和机器人。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    links = asset.find_bodies(motion_reference.cfg.link_of_interests, preserve_order=True)
    link_indices = links[0]
    # 当前 link 世界坐标位置。
    links_pos_w = asset.data.body_link_pos_w[:, link_indices]  # (batch_size, num_links, 3)
    if in_base_frame:
        # 转到 base 局部坐标系比较。
        root_pos_w = asset.data.root_pos_w
        root_quat_w = asset.data.root_quat_w
        root_pos_w_inv, root_quat_w_inv = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w)
        links_pos = math_utils.transform_points(
            links_pos_w,
            root_pos_w_inv,
            root_quat_w_inv,
        )  # (batch_size, num_links, 3)
        link_pos_ref = motion_reference.reference_frame.link_pos_b[:, 0]
    else:
        # 在世界系直接比较。
        links_pos = links_pos_w  # (batch_size, num_links, 3)
        link_pos_ref = motion_reference.reference_frame.link_pos_w[:, 0]  # (batch_size, num_links, 3)
    # link 位置误差和距离。
    link_pos_diff = links_pos - link_pos_ref  # (batch_size, num_links, 3)
    link_pos_dist = torch.norm(link_pos_diff, dim=-1)  # (batch_size, num_links)
    if masked:
        # 无效 link 不参与误差。
        link_mask = motion_reference.reference_frame.link_pos_mask[:, 0]
        link_pos_dist = link_pos_dist * link_mask  # (batch_size, num_links)
    # 只选择配置指定的 link 子集。
    link_pos_dist = link_pos_dist[:, reference_cfg.body_ids]  # (batch_size, num_links_selected)
    # 平方距离求和。
    rewards = torch.sum(torch.square(link_pos_dist), dim=-1)  # (batch_size, num_links_selected)
    return rewards


def link_pos_imitation_neg_log(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = True,
    masked: bool = False,
    min_error: float = 1e-3,  # to avoid log(0) issues
):
    """每一步计算 link 位置误差的负对数奖励。"""
    # 取出参考和机器人。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    links = asset.find_bodies(motion_reference.cfg.link_of_interests, preserve_order=True)
    link_indices = links[0]
    links_pos_w = asset.data.body_link_pos_w[:, link_indices]  # (batch_size, num_links, 3)
    if in_base_frame:
        root_pos_w = asset.data.root_pos_w
        root_quat_w = asset.data.root_quat_w
        root_pos_w_inv, root_quat_w_inv = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w)
        links_pos = math_utils.transform_points(
            links_pos_w,
            root_pos_w_inv,
            root_quat_w_inv,
        )  # (batch_size, num_links, 3)
        link_pos_ref = motion_reference.reference_frame.link_pos_b[:, 0]
    else:
        links_pos = links_pos_w  # (batch_size, num_links, 3)
        link_pos_ref = motion_reference.reference_frame.link_pos_w[:, 0]  # (batch_size, num_links, 3)
    link_pos_diff = links_pos - link_pos_ref  # (batch_size, num_links, 3)
    link_pos_dist = torch.norm(link_pos_diff, dim=-1)  # (batch_size, num_links)

    # 负对数形式：距离越小奖励越大；min_error 防止 log(0)。
    rewards = -torch.log(link_pos_dist + min_error)  # shape (batch_size, num_links)
    if masked:
        # 无效 link 不参与奖励。
        link_mask = motion_reference.reference_frame.link_pos_mask[:, 0]
        rewards = rewards * link_mask  # (batch_size, num_links)
    rewards = rewards[:, reference_cfg.body_ids]  # (batch_size, num_links_selected)
    rewards = torch.mean(rewards, dim=-1)  # (batch_size,)

    return rewards


def link_rot_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = True,
    in_relative_world_frame: bool = False,
    std: float = 0.4,
    masked: bool = False,
    combine_method: Literal["prod", "sum", "mean_prod"] = "prod",
):
    """每一步模仿参考 link 旋转的高斯奖励。

    Reward for link rotation imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the link rotations of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        in_base_frame: Whether to compute the link rotation in the base frame of the robot.
        in_relative_world_frame: Whether to compute the link position difference between the reference link pose,
            which are moved to robot's relative position.
        masked: If True, only compute rewards for links that are not masked in the reference motion.
    """
    # 取出参考和机器人。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    links = asset.find_bodies(motion_reference.cfg.link_of_interests, preserve_order=True)  # type: ignore
    link_indices = links[0]
    # 当前 link 世界系四元数。
    links_rot_w = asset.data.body_link_quat_w[:, link_indices]  # (batch_size, num_links, 4)
    if in_base_frame:
        # 当前 link 旋转转换到机器人 base 坐标系。
        root_quat_w = asset.data.root_quat_w
        root_quat_w_inv = math_utils.quat_inv(root_quat_w)  # (batch_size, 4)
        link_rot = math_utils.quat_mul(root_quat_w_inv.unsqueeze(1).expand(-1, links_rot_w.shape[1], -1), links_rot_w)
        link_rot_ref = motion_reference.reference_frame.link_quat_b[:, 0]
    elif in_relative_world_frame:
        # 相对世界系参考，常用于只关心相对姿态而非绝对位置。
        link_rot = links_rot_w
        link_rot_ref = motion_reference.reference_link_quat_relative_w
    else:
        # 世界系下直接比较 link 四元数。
        link_rot = links_rot_w
        link_rot_ref = motion_reference.reference_frame.link_quat_w[:, 0]
    # quat_error_magnitude 得到每个 link 的角度误差。
    link_rot_error_magnitude = math_utils.quat_error_magnitude(
        link_rot.reshape(-1, 4), link_rot_ref.reshape(-1, 4)
    ).reshape(
        link_rot.shape[0], link_rot.shape[1]
    )  # (batch_size, num_links)

    # 选择配置指定的 link 子集。
    link_rot_error_magnitude = link_rot_error_magnitude[:, reference_cfg.body_ids]
    # 角度误差平方。
    link_rot_error_square = torch.square(link_rot_error_magnitude)  # (batch_size, num_links_selected)
    if masked:
        # 使用 link 旋转 mask 过滤无效旋转参考。
        link_rot_mask = motion_reference.reference_frame.link_rot_mask[:, 0, reference_cfg.body_ids]
    else:
        link_rot_mask = 1

    if combine_method == "prod":
        # prod：合并 link 旋转误差后计算一个高斯奖励。
        link_rot_error_square = torch.sum(link_rot_error_square * link_rot_mask, dim=-1)
    if combine_method == "mean_prod":
        # (batch_size, num_links_selected) -> (batch_size,)
        link_rot_error_square = torch.mean(link_rot_error_square * link_rot_mask, dim=-1)

    # 高斯旋转模仿奖励。
    rewards = torch.exp(-link_rot_error_square / (std * std))

    if combine_method == "sum":
        # (batch_size, num_links_selected) -> (batch_size,)
        rewards = torch.sum(rewards * link_rot_mask, dim=-1)

    return rewards


def link_lin_vel_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = False,
    std: float = 0.4,
    masked: bool = False,
    combine_method: Literal["prod", "sum", "mean_prod"] = "prod",
):
    """每一步模仿参考 link 线速度的高斯奖励。

    Reward for link linear velocity imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the link linear velocities of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        in_base_frame: Whether to compute the link linear velocity in the base frame of the robot.
        masked: If True, only compute rewards for links that are not masked in the reference motion.
    """
    # 取出参考和机器人。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    links = asset.find_bodies(motion_reference.cfg.link_of_interests, preserve_order=True)  # type: ignore
    link_indices = links[0]
    # 当前 link 世界系线速度。
    links_lin_vel_w = asset.data.body_link_lin_vel_w[:, link_indices]  # (batch_size, num_links, 3)
    if in_base_frame:
        # 转到 base 局部系时，需要扣除 root 线速度和 root 角速度引起的刚体速度项。
        root_pos_w = asset.data.root_pos_w
        root_quat_w = asset.data.root_quat_w
        root_lin_vel_w = asset.data.root_lin_vel_w
        root_ang_vel_w = asset.data.root_ang_vel_w
        links_pos_w = asset.data.body_link_pos_w[:, link_indices]  # (batch_size, num_links, 3)
        link_pos_offset_w = links_pos_w - root_pos_w.unsqueeze(1)  # (batch_size, num_links, 3)
        link_lin_vel = math_utils.quat_apply_inverse(
            root_quat_w.unsqueeze(1).expand(-1, links_lin_vel_w.shape[1], -1),
            (
                links_lin_vel_w
                - root_lin_vel_w.unsqueeze(1)
                - torch.cross(root_ang_vel_w.unsqueeze(1), link_pos_offset_w, dim=-1)
            ),
        )  # (batch_size, num_links, 3)
        link_lin_vel_ref = motion_reference.reference_frame.link_lin_vel_b[:, 0]
    else:
        # 世界系直接比较 link 线速度。
        link_lin_vel = links_lin_vel_w
        link_lin_vel_ref = motion_reference.reference_frame.link_lin_vel_w[:, 0]
    # link 线速度误差平方。
    link_lin_vel_diff = link_lin_vel - link_lin_vel_ref  # (batch_size, num_links, 3)
    link_lin_vel_square = torch.sum(torch.square(link_lin_vel_diff), dim=-1)  # (batch_size, num_links)
    if masked:
        # 线速度通常随 link 位置有效性 mask 一起使用。
        link_lin_vel_mask = motion_reference.reference_frame.link_pos_mask[:, 0, reference_cfg.body_ids]
    else:
        link_lin_vel_mask = 1

    # 只选配置指定的 link 子集。
    link_lin_vel_square = link_lin_vel_square[:, reference_cfg.body_ids]  # (batch_size, num_links_selected)
    if combine_method == "prod":
        # (batch_size, num_links_selected) -> (batch_size,)
        link_lin_vel_square = torch.sum(link_lin_vel_square * link_lin_vel_mask, dim=-1)
    if combine_method == "mean_prod":
        # (batch_size, num_links_selected) -> (batch_size,)
        link_lin_vel_square = torch.mean(link_lin_vel_square * link_lin_vel_mask, dim=-1)

    rewards = torch.exp(-link_lin_vel_square / (std * std))

    if combine_method == "sum":
        # (batch_size, num_links_selected) -> (batch_size,)
        rewards = torch.sum(rewards * link_lin_vel_mask, dim=-1)

    return rewards


def link_ang_vel_imitation_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    in_base_frame: bool = False,
    std: float = 0.4,
    masked: bool = False,
    combine_method: Literal["prod", "sum", "mean_prod"] = "prod",
):
    """每一步模仿参考 link 角速度的高斯奖励。

    Reward for link angular velocity imitation using a Gaussian kernel.
    This reward is designed to encourage the agent to match the link angular velocities of the reference motion in EVERY timestep.
    Args:
        env: The environment object.
        asset_cfg: The configuration for the scene entity. Default is "robot".
        reference_cfg: The configuration for the scene entity. Default is "motion_reference".
        in_base_frame: Whether to compute the link angular velocity in the base frame of the robot.
        masked: If True, only compute rewards for links that are not masked in the reference motion.
    """
    # 取出参考和机器人。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    links = asset.find_bodies(motion_reference.cfg.link_of_interests, preserve_order=True)  # type: ignore
    link_indices = links[0]
    # 当前 link 世界系角速度。
    links_ang_vel_w = asset.data.body_link_ang_vel_w[:, link_indices]  # (batch_size, num_links, 3)
    if in_base_frame:
        # base 局部系角速度需要扣除 root 角速度，再旋转到 base 坐标系。
        root_quat_w = asset.data.root_quat_w
        root_ang_vel_w = asset.data.root_ang_vel_w
        link_ang_vel = math_utils.quat_apply_inverse(
            root_quat_w.unsqueeze(1).expand(-1, links_ang_vel_w.shape[1], -1),
            links_ang_vel_w - root_ang_vel_w.unsqueeze(1),
        )  # (batch_size, num_links, 3)
        link_ang_vel_ref = motion_reference.reference_frame.link_ang_vel_b[:, 0]
    else:
        # 世界系直接比较角速度。
        link_ang_vel = links_ang_vel_w
        link_ang_vel_ref = motion_reference.reference_frame.link_ang_vel_w[:, 0]
    # link 角速度误差平方。
    link_ang_vel_diff = link_ang_vel - link_ang_vel_ref  # (batch_size, num_links, 3)
    link_ang_vel_square = torch.sum(torch.square(link_ang_vel_diff), dim=-1)  # (batch_size, num_links)
    if masked:
        # 角速度通常随 link 旋转有效性 mask 一起使用。
        link_ang_vel_mask = motion_reference.reference_frame.link_rot_mask[:, 0, reference_cfg.body_ids]
    else:
        link_ang_vel_mask = 1

    # 只选配置指定的 link 子集。
    link_ang_vel_square = link_ang_vel_square[:, reference_cfg.body_ids]  # (batch_size, num_links_selected)
    if combine_method == "prod":
        # (batch_size, num_links_selected) -> (batch_size,)
        link_ang_vel_square = torch.sum(link_ang_vel_square * link_ang_vel_mask, dim=-1)
    if combine_method == "mean_prod":
        # (batch_size, num_links_selected) -> (batch_size,)
        link_ang_vel_square = torch.mean(link_ang_vel_square * link_ang_vel_mask, dim=-1)

    rewards = torch.exp(-link_ang_vel_square / (std * std))

    if combine_method == "sum":
        # (batch_size, num_links_selected) -> (batch_size,)
        rewards = torch.sum(rewards * link_ang_vel_mask, dim=-1)

    return rewards
