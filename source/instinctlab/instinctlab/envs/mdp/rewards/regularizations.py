"""正则化奖励函数模块。

提供一系列用于约束机器人运动质量的奖励/惩罚函数，主要分为以下类别：
- 常数奖励（constant_reward）：调试用
- 电机功率惩罚（motors_power_square）：减少能耗
- 加速度惩罚（body_lin_acc_*、joint_acc_*）：减少剧烈振动
- 动作变化率惩罚（action_rate_*）：减少动作抖动
- 关节偏差惩罚（joint_deviation_square）：鼓励默认姿态
- 关节力矩惩罚（joint_torques_*）：减少力矩使用
- 关节速度惩罚（joint_vel_*）：限制关节运动速度
- 关节误差高斯奖励（joint_err_gauss）：以高斯形式奖励接近默认姿态
- 软限制惩罚（joint_pos_limits_*、applied_torque_limits_*）：防止超出关节范围
- 接触惩罚（contact_slide、contact_rotate、contact_switch 等）：惩罚不良接触行为

函数命名约定：
- `*_square`：平方误差惩罚
- `*_gauss`：高斯（指数衰减）奖励，为正值在 (0,1] 范围内
- `*_l2`：L2 范数惩罚
- `*_direction_switch`：惩罚方向频繁切换（抖动）
- `*_direction_consistent`：奖励方向保持一致

注意：这些函数返回的值需要乘以 weight（奖励权重）后才是最终奖励贡献。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Sequence

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg
    from isaaclab.sensors import ContactSensor


class constant_reward(ManagerTermBase):
    """常数奖励项，用于调试和测试。权重非零时返回固定奖励值。

    可在需要时直接覆写此项来临时调试奖励设计。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 初始化 ManagerTermBase，便于该奖励保存固定返回值。
        super().__init__(cfg, env)
        # 读取机器人实例数，用于创建每个环境一个常数奖励。
        asset: Articulation = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        # reward 参数来自配置；默认 0 表示此项不贡献奖励。
        self.reward = torch.ones(asset.num_instances, device=env.device, dtype=torch.float) * cfg.params.get(
            "reward", 0.0
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ):
        # 直接返回缓存的常数张量，不依赖当前状态。
        return self.reward


def motors_power_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_stiffness: bool = True,
    normalize_by_num_joints: bool = False,
):
    """电机功率平方惩罚。

    功率近似为 ``torque * joint_vel``，再平方求和；通常配负权重用于减少能耗。
    """
    # 取出机器人 articulation。
    asset: Articulation = env.scene[asset_cfg.name]
    # 每个关节的瞬时机械功率，形状 (batch_size, num_joints)。
    power_j = asset.data.applied_torque * asset.data.joint_vel  # (batch_size, num_joints)
    if normalize_by_stiffness:
        # 按 actuator stiffness 归一化，避免高刚度关节天然功率尺度更大。
        for _, actuator in asset.actuators.items():
            power_j[:, actuator.joint_indices] /= actuator.stiffness
    # 只选择配置指定的关节子集。
    power_j = power_j[:, asset_cfg.joint_ids]  # (batch_size, num_selected_joints)
    # 平方后对关节求和，得到每个环境一个惩罚值。
    power = torch.sum(torch.square(power_j), dim=-1)  # (batch_size,)
    if normalize_by_num_joints:
        # 按关节数平均，便于不同机器人/关节子集之间比较。
        power /= power_j.shape[-1]
    return power


def body_lin_acc_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_num_bodies: bool = False,
):
    """body 世界系线加速度平方惩罚。"""
    # 读取机器人。
    asset: Articulation = env.scene[asset_cfg.name]
    # 先计算每个指定 body 的线加速度范数。
    bodies_acc = torch.norm(asset.data.body_lin_acc_w[:, asset_cfg.body_ids, :], dim=-1)  # (batch_size, num_bodies)
    # 平方加速度。
    body_lin_acc_err = torch.square(bodies_acc)  # (batch_size, num_bodies)
    # 对 body 求和。
    body_lin_acc_err = torch.sum(body_lin_acc_err, dim=-1)  # (batch_size,)

    if normalize_by_num_bodies:
        # 可选按 body 数平均。
        body_lin_acc_err /= bodies_acc.shape[-1]

    return body_lin_acc_err


def body_lin_acc_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_num_bodies: bool = False,
    torlerance: float = 10.0,
    sigma: float = 50.0,
    combine_method: str = "prod",
):
    """body 线加速度高斯奖励。

    加速度越小奖励越接近 1；超过 tolerance 的部分才进入高斯惩罚。
    """
    # 读取 body 线加速度范数。
    asset: Articulation = env.scene[asset_cfg.name]
    bodies_acc = torch.norm(asset.data.body_lin_acc_w[:, asset_cfg.body_ids, :], dim=-1)  # (batch_size, num_bodies)
    if torlerance > 0:
        # 容忍范围内的加速度不惩罚。
        bodies_acc = torch.clamp(bodies_acc - torlerance, min=0.0)
    # 每个 body 的平方误差。
    body_lin_acc_err = torch.square(bodies_acc)  # (batch_size, num_bodies)

    if combine_method == "prod":
        # prod 模式先对 body 合并误差，再进一次高斯核。
        body_lin_acc_err = torch.sum(body_lin_acc_err, dim=-1)  # (batch_size,)
        if normalize_by_num_bodies:
            body_lin_acc_err /= bodies_acc.shape[-1]

    # 高斯奖励，sigma 控制对加速度的宽容程度。
    body_lin_acc_err = torch.exp(-body_lin_acc_err / (sigma * sigma))

    if combine_method == "sum":
        # sum 模式每个 body 先各自算高斯，再求和。
        body_lin_acc_err = torch.sum(body_lin_acc_err, dim=-1)  # (batch_size,)
        if normalize_by_num_bodies:
            body_lin_acc_err /= bodies_acc.shape[-1]

    return body_lin_acc_err


def action_rate_gauss(
    env: ManagerBasedRLEnv,
    normalize_by_num_actions: bool = False,
    torlerance: float = 0,
    sigma: float = 2.0,
    combine_method: str = "prod",
):
    """动作变化率高斯奖励，用于抑制 action 抖动。"""
    # 当前 action 与上一帧 action 的逐维差值。
    action_diff_abs = torch.abs(env.action_manager.action - env.action_manager.prev_action)  # (batch_size, num_actions)
    if torlerance > 0:
        # 小动作变化不惩罚。
        action_diff_abs = torch.clamp(action_diff_abs - torlerance, min=0.0)
    # 动作变化平方。
    action_diff_err = torch.square(action_diff_abs)  # (batch_size, num_actions)

    if combine_method == "prod":
        # prod 模式先合并所有 action 维度误差。
        action_diff_err = torch.sum(action_diff_err, dim=-1)  # (batch_size,)
        if normalize_by_num_actions:
            action_diff_err /= action_diff_abs.shape[-1]

    # 高斯奖励：动作变化越小越接近 1。
    action_diff_err = torch.exp(-action_diff_err / (sigma * sigma))

    if combine_method == "sum":
        action_diff_err = torch.sum(action_diff_err, dim=-1)  # (batch_size,)
        if normalize_by_num_actions:
            action_diff_err /= action_diff_abs.shape[-1]

    return action_diff_err


def action_rate_order(
    env: ManagerBasedRLEnv,
    order: int = 2,
    action_ids: Sequence[int] | None = None,
):
    """动作变化率的任意阶惩罚。"""
    # 当前 action 与上一帧 action 的绝对差。
    action_diff_abs = torch.abs(env.action_manager.action - env.action_manager.prev_action)  # (batch_size, num_actions)
    # 对差值取 order 次幂，order=2 时是平方惩罚。
    action_diff_err = torch.pow(action_diff_abs, order)  # (batch_size, num_actions)
    if action_ids is not None:
        # 只统计指定 action 维度。
        action_diff_err = action_diff_err[:, action_ids]

    # 对 action 维度求和。
    return torch.sum(action_diff_err, dim=-1)


class action_rate_direction_switch(ManagerTermBase):
    """惩罚 action 变化方向频繁切换。

    例如 action 从增大变成减小，再变成增大，就会累积方向切换计数；
    该计数再乘以 action 变化量平方，用于压制高频抖动。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 需要跨步保存上一帧 action 和方向。
        super().__init__(cfg, env)
        self._last_action = torch.zeros_like(env.action_manager.action)
        self._last_action_direction = torch.zeros_like(env.action_manager.action)  # +1 or -1
        self._action_direction_switch_count = torch.zeros_like(env.action_manager.action, dtype=torch.float)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # episode reset 时清空历史状态，避免跨 episode 污染。
        self._last_action[env_ids] = 0.0
        self._last_action_direction[env_ids] = 0.0
        self._action_direction_switch_count[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, eps: float = 0.8, mask: bool = False):
        """Compute the action rate directional error.
        Args:
            mask: If True, the error will be masked by the current direction switch mask
        """
        # 当前 action。
        action = env.action_manager.action
        # 当前 action 相对上一帧的变化方向：+1 增大，-1 减小，0 不变。
        action_direction = torch.sign(action - self._last_action)
        # 与上一帧方向不同则认为发生方向切换。
        direction_switch = action_direction != self._last_action_direction  # (batch_size, num_actions)
        # episode 开头清零计数。
        self._action_direction_switch_count[env.episode_length_buf <= 1] = 0.0  # reset the count at the beginning
        # 指数衰减历史切换计数。
        self._action_direction_switch_count *= eps  # decay the count
        # 当前切换累加到计数中。
        self._action_direction_switch_count += direction_switch.float()  # accumulate the count

        # 动作变化幅度平方。
        action_err = torch.square(action - self._last_action)  # (batch_size, num_actions)
        if mask:
            # mask=True 时只惩罚刚发生方向切换的维度。
            action_err *= direction_switch.float()
        # 变化幅度 * 切换计数，再对 action 维求和。
        action_directional_err = torch.sum(action_err * self._action_direction_switch_count, dim=-1)  # (batch_size,)
        if torch.any(action_directional_err < 0):
            # If the action directional error is negative, it means that the action has not changed in the direction.
            # This should not happen, so we set it to zero.
            action_directional_err = torch.clamp(action_directional_err, min=0.0)

        # 更新历史 action 和方向，供下一步使用。
        self._last_action[:] = action
        self._last_action_direction[:] = action_direction

        return action_directional_err


class action_rate_direction_consistent(ManagerTermBase):
    """奖励/惩罚 action 变化方向保持一致的时间。

    当 action 变化方向持续一段时间后发生切换，会把超过 threshold 的持续时间
    作为奖励信号；positive weight 可鼓励动作变化更平滑、更持续。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 保存上一帧 action、上一帧变化方向，以及方向持续时间。
        super().__init__(cfg, env)
        self._last_action = torch.zeros_like(env.action_manager.action)
        self._last_action_direction = torch.zeros_like(env.action_manager.action)  # +1 or -1
        self._action_rate_direction_consistency_count = torch.zeros_like(env.action_manager.action, dtype=torch.float)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # reset 环境时清空该环境的历史计数。
        self._last_action[env_ids] = 0.0
        self._last_action_direction[env_ids] = 0.0
        self._action_rate_direction_consistency_count[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        action_ids: Sequence[int] | None = None,
        threshold: float = 0.5,  # seconds
        non_positive: bool = False,
        order: int = 1,  # order of the action rate consistency
    ):
        """Compute the action rate directional consistency.
        The reward is positive if the action direction is consistent with the previous action direction.
        Args:
            action_ids: If provided, only compute the reward for the specified action values.
                Due to the action manager design, user should call action_ids rather than some names.
            threshold: The minimum time duration for the action direction to be consistent before starting to reward.
            non_positive: If True, the reward will be non-positive, i.e., the reward will be zero if the action direction is consistent.
        """
        # 当前 action。
        action = env.action_manager.action
        # 当前 action 变化方向。
        action_direction = torch.sign(action - self._last_action)
        # 是否发生方向切换。
        direction_switched = action_direction != self._last_action_direction

        # 在清零计数前计算“已持续时间 - threshold”，只在发生切换的维度上结算。
        action_rate_consistency_time = (
            (self._action_rate_direction_consistency_count - threshold) * direction_switched.float()
        ).reshape(env.num_envs, -1)
        # 可选只统计部分 action 维度。
        action_rate_consistency_time = (
            action_rate_consistency_time[:, action_ids] if action_ids is not None else action_rate_consistency_time
        )
        # 用 order 控制持续时间奖励/惩罚的非线性程度，并保留正负号。
        rewards = torch.sum(
            torch.pow(torch.abs(action_rate_consistency_time), order) * torch.sign(action_rate_consistency_time), dim=-1
        )  # (num_envs,)
        if non_positive:
            # non_positive=True 时，正奖励被截断为 0，只保留惩罚部分。
            rewards = torch.clamp(rewards, max=0.0)
        # 方向未切换的维度持续时间增加一个 env step。
        self._action_rate_direction_consistency_count += env.step_dt  # increment the count

        # 发生方向切换的维度重新开始计时。
        self._action_rate_direction_consistency_count[direction_switched] = 0.0
        self._action_rate_direction_consistency_count[env.episode_length_buf <= 1] = (
            0.0  # reset the count at the beginning
        )

        # 更新历史 action 和方向。
        self._last_action[:] = action
        self._last_action_direction[:] = action_direction

        return rewards


def joint_deviation_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """关节偏离默认姿态的平方惩罚。"""
    # 读取机器人关节状态。
    asset: Articulation = env.scene[asset_cfg.name]
    # 当前关节位置 - 默认关节位置。
    joint_deviation = (
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    # 对选中关节平方求和。
    return torch.sum(torch.square(joint_deviation), dim=-1)  # (batch_size,)


class joint_torque_sign_switch(ManagerTermBase):
    """惩罚关节力矩符号切换。

    力矩频繁正负切换通常意味着 policy 抖动或控制不平滑。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 保存上一帧非零力矩，用于判断符号是否翻转。
        super().__init__(cfg, env)
        self.asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset = env.scene[self.asset_cfg.name]
        self._last_joint_torque = torch.zeros_like(self.asset.data.applied_torque[:, self.asset_cfg.joint_ids])

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        normalize_by_num_joints: bool = False,
    ):
        # 当前选中关节力矩。
        joint_torque = self.asset.data.applied_torque[:, asset_cfg.joint_ids]
        # 当前力矩符号与上一帧力矩的相反符号同号，说明发生正负切换。
        joint_torque_sign_switch = torch.clip(torch.sign(joint_torque) * torch.sign(-self._last_joint_torque), min=0.0)

        # 对所有关节切换次数求和。
        joint_torque_sign_switch_err = torch.sum(joint_torque_sign_switch, dim=-1)  # (batch_size,)

        if normalize_by_num_joints:
            joint_torque_sign_switch_err /= joint_torque.shape[-1]

        # 只用非零力矩更新历史，避免 0 符号破坏上一次有效方向。
        self._last_joint_torque[joint_torque != 0] = joint_torque[joint_torque != 0]

        return joint_torque_sign_switch_err


def joint_torques_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_stiffness: bool = False,
    normalize_by_num_joints: bool = False,
):
    """关节力矩 L2 惩罚，扩展了 stiffness 和关节数归一化选项。"""
    # 读取机器人力矩。
    asset: Articulation = env.scene[asset_cfg.name]
    # 使用绝对力矩，平方后符号本来也会消失。
    torques = torch.abs(asset.data.applied_torque)

    if normalize_by_stiffness:
        # 按 actuator stiffness 归一化不同关节的力矩尺度。
        for _, actuator in asset.actuators.items():
            torques[:, actuator.joint_indices] /= actuator.stiffness
    # 选择参与奖励的关节。
    torques = torques[:, asset_cfg.joint_ids]

    # L2 平方求和。
    torques = torch.sum(torch.square(torques), dim=-1)

    if normalize_by_num_joints:
        torques /= torques.shape[-1]

    return torques


def joint_torques_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    torlerance: float = 0.0,
    sigma: float = 0.4,
    combine_method: str = "prod",
    normalize_by_stiffness: bool = True,
    normalize_by_num_joints: bool = False,
):
    """关节力矩高斯奖励，力矩越小越接近 1。"""
    # 读取当前力矩绝对值。
    asset: Articulation = env.scene[asset_cfg.name]
    torques = torch.abs(asset.data.applied_torque)

    if normalize_by_stiffness:
        # 按 stiffness 做尺度归一化。
        for _, actuator in asset.actuators.items():
            torques[:, actuator.joint_indices] /= actuator.stiffness
    torques = torques[:, asset_cfg.joint_ids]

    if torlerance > 0:
        # 小于容忍值的力矩不惩罚。
        torques = torch.clamp(torques - torlerance, min=0.0)
    # 逐关节力矩平方。
    torques = torch.square(torques)  # (batch_size, num_joints)

    if combine_method == "prod":
        # prod 模式先求和再进高斯。
        torques = torch.sum(torques, dim=-1)
        if normalize_by_num_joints:
            torques /= torques.shape[-1]

    # 高斯奖励。
    torques = torch.exp(-torques / (sigma * sigma))

    if combine_method == "sum":
        torques = torch.sum(torques, dim=-1)
        if normalize_by_num_joints:
            torques /= torques.shape[-1]

    return torques


class joint_torques_direction_switch(ManagerTermBase):
    """惩罚关节力矩方向切换时的力矩输出。"""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 保存上一帧力矩方向和方向切换计数。
        super().__init__(cfg, env)
        self.asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset = env.scene[self.asset_cfg.name]
        self._last_torque_direction = torch.sign(self.asset.data.applied_torque[:, self.asset_cfg.joint_ids])
        self._torque_direction_switch_count = torch.zeros_like(
            self.asset.data.applied_torque[:, self.asset_cfg.joint_ids], dtype=torch.float
        )  # (batch_size, num_joints)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # reset 时清空历史方向与计数。
        self._last_torque_direction[env_ids] = 0.0
        self._torque_direction_switch_count[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        eps: float = 0.8,
        mask: bool = False,
    ):
        """Compute the joint torque directional error.
        Args:
            mask: If True, the error will be masked by the current direction switch mask
        """
        # 当前选中关节力矩。
        joint_torque = self.asset.data.applied_torque[:, self.asset_cfg.joint_ids]
        # 当前力矩方向。
        joint_torque_direction = torch.sign(joint_torque)
        # 判断方向是否切换。
        direction_switch = joint_torque_direction != self._last_torque_direction

        # episode 开头清零；随后衰减历史计数并累加当前切换。
        self._torque_direction_switch_count[env.episode_length_buf <= 1] = 0.0  # reset the count at the beginning
        self._torque_direction_switch_count *= eps  # decay the count
        self._torque_direction_switch_count += direction_switch.float()  # accumulate the count

        # 力矩平方作为基础惩罚。
        joint_torque_err = torch.square(joint_torque)  # (batch_size, num_joints)
        if mask:
            joint_torque_err *= direction_switch.float()
        # 切换越频繁，对同样力矩的惩罚越大。
        joint_torque_directional_err = torch.sum(
            joint_torque_err * self._torque_direction_switch_count, dim=-1
        )  # (batch_size,)
        if torch.any(joint_torque_directional_err < 0):
            # If the joint torque directional error is negative, it means that the joint torque has not changed in the direction.
            # This should not happen, so we set it to zero.
            joint_torque_directional_err = torch.clamp(joint_torque_directional_err, min=0.0)
        self._last_torque_direction[:] = joint_torque_direction

        return joint_torque_directional_err


class joint_acc_l2_step(ManagerTermBase):
    """按 env step 差分计算关节加速度 L2 惩罚。

    这里不用 asset.data.joint_acc，而是用相邻 env step 的 joint_vel 差分，
    因为底层仿真步的 joint_acc 在某些场景下更不稳定。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 保存上一 env step 的关节速度。
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self._last_joint_vel = torch.zeros_like(self.asset.data.joint_vel)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        normalize_by_num_joints: bool = False,
    ):
        # env step 时间间隔。
        step_dt = env.step_dt
        # 加速度近似 = 速度差 / dt。
        joint_acc = (self.asset.data.joint_vel - self._last_joint_vel) / step_dt
        joint_acc_err = torch.square(joint_acc[:, asset_cfg.joint_ids])  # (batch_size, num_joints)

        if normalize_by_num_joints:
            joint_acc_err = torch.sum(joint_acc_err, dim=-1) / joint_acc.shape[-1]
        else:
            joint_acc_err = torch.sum(joint_acc_err, dim=-1)

        # 更新历史速度。
        self._last_joint_vel[:] = self.asset.data.joint_vel
        return joint_acc_err

    def reset(self, env_ids: Sequence[int] | slice):
        # reset 时清空上一帧速度，避免跨 episode 差分。
        self._last_joint_vel[env_ids] = 0.0


def joint_acc_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_num_joints: bool = False,
    torlerance: float = 10.0,
    sigma: float = 150,
    combine_method: str = "prod",
):
    """关节加速度高斯奖励。"""
    # 使用 IsaacLab 提供的 joint_acc，并选取配置关节。
    asset: Articulation = env.scene[asset_cfg.name]
    joint_acc = torch.abs(asset.data.joint_acc[:, asset_cfg.joint_ids])
    if torlerance > 0:
        # 容忍范围内加速度不惩罚。
        joint_acc = torch.clamp(joint_acc - torlerance, min=0.0)
    # 逐关节加速度平方。
    joint_acc_err = torch.square(joint_acc)  # (batch_size, num_joints)

    if combine_method == "prod":
        joint_acc_err = torch.sum(joint_acc_err, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            joint_acc_err /= joint_acc.shape[-1]

    # 高斯奖励。
    joint_acc_err = torch.exp(-joint_acc_err / (sigma * sigma))

    if combine_method == "sum":
        joint_acc_err = torch.sum(joint_acc_err, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            joint_acc_err /= joint_acc.shape[-1]

    return joint_acc_err


class joint_acc_gauss_step(ManagerTermBase):
    """按 env step 差分计算关节加速度的高斯奖励。

    与 joint_acc_l2_step 一样，用上一帧速度差分得到更稳定的 env-step 加速度。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 保存上一 env step 的关节速度。
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self._last_joint_vel = torch.zeros_like(self.asset.data.joint_vel)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        normalize_by_num_joints: bool = False,
        torlerance: float = 10.0,
        sigma: float = 150,
        combine_method: str = "prod",
    ):
        # 用 env step 的速度差分估计加速度。
        step_dt = env.step_dt
        joint_acc = (self.asset.data.joint_vel - self._last_joint_vel) / step_dt

        # 取绝对值和关节子集。
        joint_acc = torch.abs(joint_acc[:, asset_cfg.joint_ids])
        if torlerance > 0:
            joint_acc = torch.clamp(joint_acc - torlerance, min=0.0)
        joint_acc_err = torch.square(joint_acc)  # (batch_size, num_joints)

        if combine_method == "prod":
            joint_acc_err = torch.sum(joint_acc_err, dim=-1)
            if normalize_by_num_joints:
                joint_acc_err /= joint_acc.shape[-1]

        joint_acc_err = torch.exp(-joint_acc_err / (sigma * sigma))

        if combine_method == "sum":
            joint_acc_err = torch.sum(joint_acc_err, dim=-1)
            if normalize_by_num_joints:
                joint_acc_err /= joint_acc.shape[-1]

        # 更新历史速度。
        self._last_joint_vel[:] = self.asset.data.joint_vel
        return joint_acc_err

    def reset(self, env_ids: Sequence[int] | slice):
        self._last_joint_vel[env_ids] = 0.0


class joint_acc_direction_switch(ManagerTermBase):
    """惩罚关节加速度方向频繁切换。

    用关节速度差的符号近似加速度方向，方向切换越频繁，惩罚越大。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 保存上一帧速度、上一帧加速度方向和切换计数。
        super().__init__(cfg, env)
        self.asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset: Articulation = env.scene[self.asset_cfg.name]
        self._last_vel = torch.zeros_like(self.asset.data.joint_vel[:, self.asset_cfg.joint_ids])
        self._last_acc_direction = torch.zeros_like(self.asset.data.joint_vel[:, self.asset_cfg.joint_ids])  # +1 or -1
        self._joint_acc_direction_switch_count = torch.zeros_like(
            self.asset.data.joint_vel[:, self.asset_cfg.joint_ids], dtype=torch.float
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._last_vel[env_ids] = 0.0
        self._last_acc_direction[env_ids] = 0.0
        self._joint_acc_direction_switch_count[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        eps: float = 0.8,
        mask: bool = False,
    ):
        """
        Args:
            mask: If True, the error will be masked by the current direction switch mask
        """
        # 当前关节速度。
        joint_vel = self.asset.data.joint_vel[:, asset_cfg.joint_ids]
        # 速度差的符号表示加速度方向。
        joint_acc_direction = torch.sign(joint_vel - self._last_vel)
        # 判断加速度方向是否切换。
        direction_switch = joint_acc_direction != self._last_acc_direction  # (batch_size, num_joints)
        self._joint_acc_direction_switch_count[env.episode_length_buf <= 1] = 0.0  # reset the count at the beginning
        self._joint_acc_direction_switch_count *= eps  # decay the count
        self._joint_acc_direction_switch_count += direction_switch.float()  # accumulate the count

        # 速度差平方作为近似加速度惩罚。
        joint_acc = torch.square(joint_vel - self._last_vel)  # (batch_size, num_joints)
        if mask:
            joint_acc *= direction_switch.float()
        joint_acc_directional = torch.sum(joint_acc * self._joint_acc_direction_switch_count, dim=-1)  # (batch_size,)
        if torch.any(joint_acc_directional < 0):
            # If the joint acceleration directional error is negative, it means that the joint acceleration has not changed in the direction.
            # This should not happen, so we set it to zero.
            joint_acc_directional = torch.clamp(joint_acc_directional, min=0.0)
        # 更新历史速度和方向。
        self._last_vel[:] = joint_vel
        self._last_acc_direction[:] = joint_acc_direction
        return joint_acc_directional


def joint_vel_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_num_joints: bool = False,
    torlerance: float = 1.0,
    sigma: float = 50.0,
    combine_method: str = "prod",
):
    """关节速度高斯奖励，鼓励关节速度保持较小。"""
    # 读取关节速度绝对值。
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    if torlerance > 0:
        # 小速度容忍。
        joint_vel = torch.clamp(joint_vel - torlerance, min=0.0)
    # 速度平方。
    joint_vel_err = torch.square(joint_vel)  # (batch_size, num_joints)

    if combine_method == "prod":
        joint_vel_err = torch.sum(joint_vel_err, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            joint_vel_err /= joint_vel.shape[-1]

    # 高斯奖励。
    joint_vel_err = torch.exp(-joint_vel_err / (sigma * sigma))

    if combine_method == "sum":
        joint_vel_err = torch.sum(joint_vel_err, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            joint_vel_err /= joint_vel.shape[-1]

    return joint_vel_err


class joint_vel_direction_switch(ManagerTermBase):
    """惩罚关节速度方向频繁切换。

    速度方向在正负之间频繁切换通常对应抖动。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        # 保存上一帧速度方向和切换计数。
        super().__init__(cfg, env)
        self.asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset: Articulation = env.scene[self.asset_cfg.name]
        self._last_vel_direction = torch.sign(self.asset.data.joint_vel[:, self.asset_cfg.joint_ids])
        self._joint_vel_direction_switch_count = torch.zeros_like(
            self.asset.data.joint_vel[:, self.asset_cfg.joint_ids], dtype=torch.float
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._last_vel_direction[env_ids] = 0.0
        self._joint_vel_direction_switch_count[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        eps: float = 0.8,
        mask: bool = False,
    ):
        """Compute the joint velocity directional error.
        Args:
            mask: If True, the error will be masked by the current direction switch mask
        """
        # 当前关节速度与方向。
        joint_vel = self.asset.data.joint_vel[:, asset_cfg.joint_ids]
        joint_vel_direction = torch.sign(joint_vel)
        # 判断速度方向是否改变。
        direction_switch = joint_vel_direction != self._last_vel_direction
        self._joint_vel_direction_switch_count[env.episode_length_buf <= 1] = 0.0  # reset the count at the beginning
        self._joint_vel_direction_switch_count *= eps  # decay the count
        self._joint_vel_direction_switch_count += direction_switch.float()  # accumulate the count

        # 速度平方作为基础惩罚。
        joint_vel_err = torch.square(joint_vel)  # (batch_size, num_joints)
        if mask:
            joint_vel_err *= direction_switch.float()
        joint_vel_directional_err = torch.sum(
            joint_vel_err * self._joint_vel_direction_switch_count, dim=-1
        )  # (batch_size,)
        if torch.any(joint_vel_directional_err < 0):
            # If the joint velocity directional error is negative, it means that the joint velocity has not changed in the direction.
            # This should not happen, so we set it to zero.
            joint_vel_directional_err = torch.clamp(joint_vel_directional_err, min=0.0)
        # 更新历史速度方向。
        self._last_vel_direction[:] = joint_vel_direction
        return joint_vel_directional_err


def joint_err_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_num_joints: bool = False,
    torlerance: float = 0.57,
    sigma: float = 9.0,
    combine_method: str = "prod",
):
    """关节偏离默认姿态的高斯奖励。"""
    # 当前关节位置和默认位置差。
    asset: Articulation = env.scene[asset_cfg.name]
    joint_diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    # 只关心偏离幅度。
    joint_err = torch.abs(joint_diff)
    if torlerance > 0:
        # 容忍区间内偏差不惩罚。
        joint_err = torch.clamp(joint_err - torlerance, min=0.0)
    joint_err_ = torch.square(joint_err)  # (batch_size, num_joints)

    if combine_method == "prod":
        joint_err_ = torch.sum(joint_err_, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            joint_err_ /= joint_diff.shape[-1]

    joint_err_ = torch.exp(-joint_err_ / (sigma * sigma))

    if combine_method == "sum":
        joint_err_ = torch.sum(joint_err_, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            joint_err_ /= joint_diff.shape[-1]

    return joint_err_


"""
Common Soft limits

以下函数处理“软限制”：不是硬性终止，而是在接近或超过限制时通过 reward/penalty
引导策略回到安全范围。
"""


def joint_pos_limits_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_num_joints: bool = False,
    normalize_by_limits: bool = False,  # if True, normalize by the joint limits range
    sigma: float = 0.1,
    combine_method: str = "prod",
):
    """关节位置软限位高斯奖励。"""
    # 读取机器人。
    asset: Articulation = env.scene[asset_cfg.name]
    # 低于下限的超出量；未低于时为 0。
    out_of_limits = -(
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
    ).clip(max=0.0)
    # 高于上限的超出量；未高于时为 0。
    out_of_limits += (
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
    ).clip(min=0.0)
    # 超限量平方。
    out_of_limits_err = torch.square(out_of_limits)

    if normalize_by_limits:
        # 按关节范围大小归一化，使大范围和小范围关节尺度更一致。
        out_of_limits_err /= torch.square(
            asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
            - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
        )

    if combine_method == "prod":
        out_of_limits_err = torch.sum(out_of_limits_err, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            out_of_limits_err /= out_of_limits.shape[-1]

    # 高斯奖励，超限越多越接近 0。
    out_of_limits_err = torch.exp(-out_of_limits_err / (sigma * sigma))

    if combine_method == "sum":
        out_of_limits_err = torch.sum(out_of_limits_err, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            out_of_limits_err /= out_of_limits.shape[-1]

    return out_of_limits_err


def applied_torque_limits_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_stiffness: bool = True,  # whether to normalize by the joint stiffness
    normalize_by_num_joints: bool = False,
    sigma: float = 0.3,
    combine_method: str = "prod",
):
    """applied_torque 与 computed_torque 差值的高斯奖励。

    这个差值可近似反映 actuator 输出是否触及或偏离可实现力矩。
    """
    # 读取机器人。
    asset: Articulation = env.scene[asset_cfg.name]
    # TODO: We need to fix this to support implicit joints.
    # applied_torque 与 computed_torque 的差值越大，说明力矩限制/饱和越明显。
    out_of_limits = torch.abs(asset.data.applied_torque - asset.data.computed_torque)
    if normalize_by_stiffness:
        for _, actuator in asset.actuators.items():
            out_of_limits[:, actuator.joint_indices] /= actuator.stiffness
    out_of_limits = out_of_limits[:, asset_cfg.joint_ids]  # (batch_size, num_selected_joints)

    out_of_limits_err = torch.square(out_of_limits)

    if combine_method == "prod":
        out_of_limits_err = torch.sum(out_of_limits_err, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            out_of_limits_err /= out_of_limits.shape[-1]

    # 高斯奖励。
    out_of_limits_err = torch.exp(-out_of_limits_err / (sigma * sigma))

    if combine_method == "sum":
        out_of_limits_err = torch.sum(out_of_limits_err, dim=-1)  # (batch_size,)
        if normalize_by_num_joints:
            out_of_limits_err /= out_of_limits.shape[-1]

    return out_of_limits_err


def applied_torque_limits_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_stiffness: bool = True,  # whether to normalize by the joint stiffness
    normalize_by_num_joints: bool = False,
):
    """applied_torque 与 computed_torque 差值的平方惩罚。"""
    # 读取机器人。
    asset: Articulation = env.scene[asset_cfg.name]
    # 差值越大，惩罚越大。
    out_of_limits = torch.abs(asset.data.applied_torque - asset.data.computed_torque)
    if normalize_by_stiffness:
        for _, actuator in asset.actuators.items():
            out_of_limits[:, actuator.joint_indices] /= actuator.stiffness
    out_of_limits = out_of_limits[:, asset_cfg.joint_ids]  # (batch_size, num_selected_joints)

    out_of_limits_err = torch.sum(torch.square(out_of_limits), dim=-1)  # (batch_size,)

    if normalize_by_num_joints:
        out_of_limits_err /= out_of_limits.shape[-1]

    return out_of_limits_err


def applied_torque_limits_by_ratio(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    limit_ratio: float = 0.8,
):
    """当 applied torque 超过关节力矩上限指定比例时进行惩罚。"""
    # 读取机器人和关节力矩上限。
    asset: Articulation = env.scene[asset_cfg.name]

    joint_effort_limits = asset.data.joint_effort_limits  # (num_envs, num_joints)
    joint_effort_limits = joint_effort_limits[:, asset_cfg.joint_ids]

    # 当前 applied torque 取绝对值。
    applied_torque = asset.data.applied_torque[:, asset_cfg.joint_ids]
    applied_torque = torch.abs(applied_torque)

    # 超过 limit_ratio * limit 的部分才计入惩罚。
    out_of_limits = (applied_torque - joint_effort_limits * limit_ratio).clip(min=0)
    out_of_limits_err = torch.sum(torch.square(out_of_limits), dim=-1)  # (num_envs,)

    return out_of_limits_err


def contact_slide(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ang_vel_penalty: bool = False,
    threshold: float = 0.1,
) -> torch.Tensor:
    """惩罚接触状态下的 body 滑动。

    This function penalizes the agent for sliding its body on the ground. The reward is computed as the
    norm of the linear velocity of the body multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the body are in contact with the ground.
    """
    # 读取接触传感器。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # 在历史窗口内，只要接触力范数超过 threshold，就认为该 body 正在接触。
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > threshold
    )
    # 读取机器人 body 速度。
    asset = env.scene[asset_cfg.name]

    # 只取 xy 平面线速度，用于惩罚贴地滑动。
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    # 可选惩罚 xy 平面角速度。
    body_ang_vel = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :2]
    # 只有接触 body 的速度会计入滑动惩罚。
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    if ang_vel_penalty:
        # 额外叠加接触 body 的角速度惩罚。
        reward = reward + torch.sum(body_ang_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def contact_rotate(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.1,
) -> torch.Tensor:
    """惩罚接触状态下的 body 旋转。

    This function penalizes the agent for rotating its body when in contact. The reward is computed as the
    norm of the angular velocity of the body multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the body are in contact with a static object.
    """
    # 读取接触传感器。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # 根据历史接触力判断当前 body 是否处于接触状态。
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > threshold
    )
    # 读取机器人。
    asset = env.scene[asset_cfg.name]

    # 接触 body 的 xy 角速度越大，惩罚越大。
    body_ang_vel = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_ang_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def contact_switch(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, count_contact: bool = True, count_air: bool = True
) -> torch.Tensor:
    """统计首次接触或首次离地事件次数。"""
    # 读取接触传感器。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # 计算当前 step 内是否首次接触/首次离地。
    # is_contact: (batch_size, num_bodies)
    # is_first_contact: (batch_size, num_bodies)
    # is_first_detached: (batch_size, num_bodies)
    is_first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    # last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    is_first_air = contact_sensor.compute_first_air(env.step_dt)[:, sensor_cfg.body_ids]
    # last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]

    # 根据开关决定是否统计首次接触或首次离地。
    if not count_contact:
        is_first_contact[:] = 0
    if not count_air:
        is_first_air[:] = 0

    # 对 body 维求和，返回每个环境的事件次数。
    reward = torch.sum(is_first_contact.int() + is_first_air.int(), dim=-1)  # (batch_size,)
    return reward


def contact_air_time(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.0,
) -> torch.Tensor:
    """奖励脚首次落地前的腾空时间。"""
    # 读取接触传感器。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # 只在首次接触那一帧结算上一段腾空时间。
    is_first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    # 每个 body 上一次离地持续时间。
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    # 超过 threshold 的腾空时间作为奖励。
    reward = torch.sum((last_air_time - threshold) * is_first_contact, dim=-1)  # (batch_size,)
    return reward


def contact_stay_time(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.0,
) -> torch.Tensor:
    """奖励脚首次离地前的接触持续时间。"""
    # 读取接触传感器。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # 只在首次离地那一帧结算上一段接触时间。
    is_first_air = contact_sensor.compute_first_air(env.step_dt)[:, sensor_cfg.body_ids]
    # 每个 body 上一次接触持续时间。
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    # 超过 threshold 的接触时间作为奖励。
    reward = torch.sum((last_contact_time - threshold) * is_first_air, dim=-1)  # (batch_size,)
    return reward
