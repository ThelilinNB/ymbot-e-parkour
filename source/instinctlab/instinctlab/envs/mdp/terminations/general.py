"""终止条件通用函数模块。

提供 Isaac Lab 中未实现但常用的终止条件检测函数，包括：
- 数据集耗尽检测（dataset_exhausted）
- 地形越界检测（terrain_out_of_bounds）
- 异常运动状态检测（abnormal_lin_vel、abnormal_ang_vel 等）
- 非法重置接触检测（illegal_reset_contact）
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Sequence

from isaaclab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from instinctlab.motion_reference import MotionReferenceManager


def dataset_exhausted(
    env: ManagerBasedRLEnv,
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    reset_without_notice: bool = False,
    print_reason: bool = False,
) -> torch.Tensor:
    """检测动作数据集是否耗尽（当前帧索引超出参考序列范围）。

    Args:
        env: 环境对象。
        reference_cfg: 运动参考管理器实体配置。
        reset_without_notice: 若为 True，数据集耗尽时自动重置而不触发终止。
        print_reason: 若为 True，打印触发终止的数量。

    Returns:
        布尔张量 shape=(num_envs,)，True 表示该环境数据集已耗尽。
    """
    # 从场景中取出 MotionReferenceManager；它维护每个环境当前参考帧是否有效。
    motion_reference: MotionReferenceManager = env.scene[reference_cfg.name]
    # 检查当前瞄准帧（aiming_frame_idx）是否仍有效。
    # data.validity 形状通常为 (num_envs, num_frames)，True 表示该帧有合法参考数据。
    # ALL_INDICES 是 [0, 1, ..., num_envs-1]，用于批量取每个环境自己的 aiming_frame_idx。
    return_ = torch.logical_not(
        motion_reference.data.validity[motion_reference.ALL_INDICES, motion_reference.aiming_frame_idx]
    )  # shape: [N,]
    if print_reason and return_.any():
        # 打印当前有多少环境因为参考数据耗尽触发终止。
        print("dataset_exhausted: ", return_.sum())
    if reset_without_notice:
        # 自动重置耗尽的环境，不触发终止信号；适合把参考数据循环使用的场景。
        motion_reference.reset(env_ids=return_.nonzero(as_tuple=True)[0])
        # 清空终止标记，告诉 termination manager 这些环境不需要结束 episode。
        return_[:] = False
    return return_


def terrain_out_of_bounds(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    distance_buffer: float = 3.0,
    print_reason: bool = False,
) -> torch.Tensor:
    """检测机器人是否移动到地形边界附近（过于接近边缘则触发终止）。

    Args:
        env: 环境对象。
        asset_cfg: 机器人资产配置。
        distance_buffer: 距地形边缘的安全缓冲距离（米）。
        print_reason: 若为 True，打印触发终止的数量。

    Returns:
        布尔张量 shape=(num_envs,)，True 表示该环境越界。
    """
    if env.scene.cfg.terrain.terrain_type == "plane":
        # 平面地形没有有限边界，直接返回全 False。
        return torch.zeros(
            (env.num_envs,), device=env.device, dtype=torch.bool
        )
    elif env.scene.cfg.terrain.terrain_type == "generator":
        # generator 地形由多个 tile 组成，需要根据行列数和边框宽度计算整体地图范围。
        terrain_gen_cfg = env.scene.terrain.cfg.terrain_generator
        # 单个 tile 的宽度和长度。
        grid_width, grid_length = terrain_gen_cfg.size
        # tile 行列数。
        n_rows, n_cols = terrain_gen_cfg.num_rows, terrain_gen_cfg.num_cols
        # 地图四周额外边框宽度。
        border_width = terrain_gen_cfg.border_width
        # 计算整体地图大小；注意 x 方向对应 rows，y 方向对应 cols。
        map_width = n_rows * grid_width + 2 * border_width
        map_height = n_cols * grid_length + 2 * border_width

        # 取出机器人 root 世界坐标。
        asset: RigidObject = env.scene[asset_cfg.name]

        # 检查 x/y 方向是否超出地图范围（留出 distance_buffer 缓冲）。
        # 超出缓冲区说明机器人已经接近边缘，继续走可能掉出地形或采样到无效高度。
        x_out_of_bounds = torch.abs(asset.data.root_pos_w[:, 0]) > 0.5 * map_width - distance_buffer
        y_out_of_bounds = torch.abs(asset.data.root_pos_w[:, 1]) > 0.5 * map_height - distance_buffer
        # 只要 x 或 y 任一方向越界，就终止该环境。
        return_ = torch.logical_or(x_out_of_bounds, y_out_of_bounds)
        if print_reason and return_.any():
            print(f"The base is out of the terrain border:", return_.sum())
        return return_
    else:
        raise ValueError("Received unsupported terrain type, must be either 'plane' or 'generator'.")


def abnormal_lin_vel(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_value: float = 40.0,  # 最大线速度 [m/s]
):
    """检测机器人线速度是否异常（超过阈值则触发终止，通常表示仿真爆炸）。

    Args:
        max_value: 线速度阈值，单位 m/s，默认 40.0。

    Returns:
        布尔张量 shape=(num_envs,)。
    """
    # 读取机器人 root 世界系线速度。
    asset = env.scene[asset_cfg.name]
    # 若线速度范数超过阈值，通常意味着仿真数值爆炸或被弹飞。
    return torch.norm(asset.data.root_lin_vel_w, dim=-1) > max_value


def abnormal_ang_vel(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_value: float = 40.0,  # 最大角速度 [rad/s]
):
    """检测机器人角速度是否异常（超过阈值则触发终止）。

    Args:
        max_value: 角速度阈值，单位 rad/s，默认 40.0。

    Returns:
        布尔张量 shape=(num_envs,)。
    """
    # 读取机器人 root 世界系角速度。
    asset = env.scene[asset_cfg.name]
    # 角速度过大通常表示姿态爆炸、碰撞异常或控制不稳定。
    return torch.norm(asset.data.root_ang_vel_w, dim=-1) > max_value


def abnormal_joint_vel(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_value: float = 40.0,  # 最大关节速度 [rad/s]
):
    """检测任意关节速度是否异常（任一关节超过阈值则触发终止）。

    Args:
        max_value: 关节速度阈值，单位 rad/s，默认 40.0。

    Returns:
        布尔张量 shape=(num_envs,)。
    """
    # 读取所有关节速度。
    asset = env.scene[asset_cfg.name]
    # 任意关节速度绝对值超过阈值，就认为该环境异常。
    return torch.any(torch.abs(asset.data.joint_vel) > max_value, dim=-1)


def abnormal_joint_acc(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_value: float = 4000.0,  # 最大关节加速度 [rad/s^2]
):
    """检测任意关节加速度是否异常（任一关节超过阈值则触发终止）。

    Args:
        max_value: 关节加速度阈值，单位 rad/s²，默认 4000.0。

    Returns:
        布尔张量 shape=(num_envs,)。
    """
    # 读取所有关节加速度。
    asset = env.scene[asset_cfg.name]
    # 任意关节加速度绝对值超过阈值，就认为该环境异常。
    return torch.any(torch.abs(asset.data.joint_acc) > max_value, dim=-1)


class illegal_reset_contact(ManagerTermBase):
    """非法重置接触检测。

    检测机器人在重置后的前 N 步内，是否与环境发生超阈值的非法接触。
    用于过滤由随机化初始姿态导致的"卡住/穿模"重置情况。
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        """初始化非法接触检测器。

        Args:
            cfg: 配置对象，需包含 threshold、sensor_cfg、episode_length_threshold 等参数。
            env: RL 环境实例。
        """
        # ManagerTermBase 允许该终止条件保存跨步计数器。
        super().__init__(cfg, env)
        self.threshold = cfg.params["threshold"]                           # 接触力阈值（牛顿）
        self.sensor_cfg = cfg.params["sensor_cfg"]                        # 接触传感器配置
        self.print_reason = cfg.params.get("print_reason", False)         # 是否打印触发原因
        self.episode_length_threshold = cfg.params.get("episode_length_threshold", 1)  # 观察窗口步数
        # 记录每个环境累计的非法接触次数；形状为 (num_envs,)。
        self.illegal_contact_counter = torch.zeros(env.num_envs, device=env.device, dtype=torch.int)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        threshold: float,
        sensor_cfg: SceneEntityCfg,
        print_reason: bool = False,
        episode_length_threshold: int = 1,
    ) -> torch.Tensor:
        """检测重置早期是否发生非法接触。

        在剧集开始的 episode_length_threshold 步内，若累计非法接触次数达到阈值，则终止。

        Args:
            threshold: 接触力阈值（牛顿）。
            sensor_cfg: 接触传感器配置。
            episode_length_threshold: 早期观察步数上限。

        Returns:
            布尔张量 shape=(num_envs,)。
        """
        # 取出接触传感器，里面保存历史窗口内的净接触力。
        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        # net_forces_w_history 形状通常为 (num_envs, history_len, num_bodies, 3)。
        net_contact_forces = contact_sensor.data.net_forces_w_history
        # 对历史窗口取最大接触力，再对指定 body 判断是否超过阈值。
        # 最外层 any 表示任意指定 body 非法接触就算该环境触发一次。
        contacts = torch.any(
            torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold, dim=1
        )
        # 将本 step 检测到的非法接触累加到每个环境的计数器。
        self.illegal_contact_counter += contacts.int()
        # 仅在剧集早期（前 episode_length_threshold 步）检测。
        # 如果早期非法接触次数也达到阈值，说明 reset 初态本身可能不合法。
        return_ = torch.logical_and(
            self.illegal_contact_counter >= episode_length_threshold,
            env.episode_length_buf <= episode_length_threshold,
        )
        if return_.any() and print_reason:
            # 打印触发环境数，方便定位 reset 随机化/初始姿态问题。
            print(f"illegal_reset_contact: {return_.sum()} envs")
        return return_

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        """重置指定环境的非法接触计数器。"""
        if env_ids is None:
            # None 表示重置所有环境的计数器。
            env_ids = slice(None)
        # 清空被 reset 环境的非法接触累计次数。
        self.illegal_contact_counter[env_ids] = 0
