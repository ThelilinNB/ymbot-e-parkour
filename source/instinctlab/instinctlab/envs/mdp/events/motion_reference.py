from __future__ import annotations

import math
import torch
import tqdm
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

from instinctlab.motion_reference import MotionReferenceManager

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from instinctlab.envs.mdp import BeyondMimicAdaptiveWeighting
    from instinctlab.motion_reference import MotionReferenceData


def virtualize_articulation(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot_reference"),
):
    """将参考机器人 articulation 虚拟化。

    该事件通常用于 ``robot_reference``：参考体只负责展示或提供状态，不参与动力学。
    当前实现通过禁用重力让参考体不受物理影响。
    """
    asset: Articulation = env.scene[asset_cfg.name]

    # PhysX view 接口需要 CPU int env ids。
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, dtype=torch.int, device="cpu")
    else:
        env_ids = env_ids.cpu().to(torch.int)

    # 选择 articulation 中的所有 body；body_ids 目前只用于构建完整 env-body 网格。
    body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")

    # 构建 env/body 组合索引，保留给后续可能的逐 body 物理属性设置。
    env_ids, body_ids = torch.meshgrid(env_ids, body_ids)

    # 读取 mass 只是为了得到与 PhysX view 匹配的形状。
    masses = asset.root_physx_view.get_masses()

    # 禁用重力，使参考 articulation 不会因仿真重力下落。
    asset.root_physx_view.set_disable_gravities(torch.ones_like(masses).to(torch.bool), env_ids)


def match_motion_ref_with_scene(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    motion_ref_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
):
    """在 startup 阶段把 motion reference 与 scene 信息对齐。"""
    print("[Event] Match motion reference with scene.")
    motion_ref: MotionReferenceManager = env.scene[motion_ref_cfg.name]
    # match_scene 会根据真实 scene 中的机器人、link 名称等信息完成内部索引匹配。
    motion_ref.match_scene(env.scene)


def reset_robot_state_by_reference(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    motion_ref_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    position_offset: list = [0.0, 0.0, 0.1],
    dof_vel_ratio: float = 0.5,
    base_lin_vel_ratio: float = 0.5,
    base_ang_vel_ratio: float = 0.5,
    randomize_pose_range: dict[str, tuple[float, float]] = {},
    randomize_velocity_range: dict[str, tuple[float, float]] = {},
    randomize_joint_pos_range: tuple[float, float] = (0.0, 0.0),
    reset_joint_pos_bounds: tuple[list[float], list[float]] | None = None,
):
    """根据 motion reference 重置机器人状态，并可叠加随机扰动。

    常用于 imitation/motion tracking 任务：episode 起点直接放到参考运动的初始
    状态附近，再通过位置、速度、关节噪声增加鲁棒性。

    Args:
        env: The environment instance.
        env_ids: Environment IDs to reset.
        motion_ref_cfg: Motion reference configuration.
        asset_cfg: Robot asset configuration.
        position_offset: Position offset to apply [x, y, z].
        dof_vel_ratio: Ratio to scale joint velocities.
        base_lin_vel_ratio: Ratio to scale base linear velocities.
        base_ang_vel_ratio: Ratio to scale base angular velocities.
        randomize_pose_range: Optional pose randomization ranges for ["x", "y", "z", "roll", "pitch", "yaw"].
        randomize_velocity_range: Optional velocity randomization ranges for ["x", "y", "z", "roll", "pitch", "yaw"].
        randomize_joint_pos_range: Optional joint position randomization range (min, max).
        reset_joint_pos_bounds: Optional per-joint lower and upper bounds applied
            only to the simulator reset state, not to the AMP reference data.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    motion_ref: MotionReferenceManager = env.scene[motion_ref_cfg.name]

    # motion reference 作为 sensor 已在 scene.reset(...) 中 reset，这里只读取其当前数据。
    # motion reference (as sensor) is already reset(ed) in scene.reset(...)
    # motion_ref.reset(env_ids)

    # 访问 data 会触发 motion reference 更新；随后读取本轮 reset 使用的初始参考状态。
    data: MotionReferenceData = motion_ref.data  # triggering the motion reference to update the data.
    motion_ref_init_state = motion_ref.get_init_reference_state(env_ids)

    # 参考 base 位置加上固定 offset，通常用于避免初始化时与地面穿透。
    base_pos_w = motion_ref_init_state.base_pos_w
    base_pos_w = motion_ref_init_state.base_pos_w + torch.tensor(
        position_offset, device=motion_ref_init_state.base_pos_w.device
    ).unsqueeze(0)

    # 可选：对初始 root 位姿叠加 6D 随机扰动。
    if randomize_pose_range:
        # 随机范围键为 x/y/z/roll/pitch/yaw，缺省键默认不扰动。
        range_list = [randomize_pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=base_pos_w.device)
        rand_samples = math_utils.sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=base_pos_w.device
        )

        # 平移扰动直接加到参考世界坐标。
        base_pos_w += rand_samples[:, 0:3]

        # 姿态扰动以欧拉角采样，再左乘到参考姿态上。
        orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        base_quat_w = math_utils.quat_mul(orientations_delta, motion_ref_init_state.base_quat_w)
    else:
        base_quat_w = motion_ref_init_state.base_quat_w

    # 写入 root pose: [position, quaternion]。
    asset.write_root_pose_to_sim(
        torch.cat(
            [
                base_pos_w,
                base_quat_w,
            ],
            dim=-1,
        ),
        env_ids=env_ids,
    )

    # 按比例缩放参考速度，并可选叠加随机速度扰动。
    base_lin_vel_w = motion_ref_init_state.base_lin_vel_w * base_lin_vel_ratio
    base_ang_vel_w = motion_ref_init_state.base_ang_vel_w * base_ang_vel_ratio
    if randomize_velocity_range:
        # 速度扰动键同样使用 x/y/z/roll/pitch/yaw，后 3 维对应角速度扰动。
        range_list = [randomize_velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=base_lin_vel_w.device)
        vel_samples = math_utils.sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=base_lin_vel_w.device
        )

        # 前三维加到线速度，后三维加到角速度。
        base_lin_vel_w += vel_samples[:, 0:3]
        base_ang_vel_w += vel_samples[:, 3:6]

    # 写入 root velocity: [linear velocity, angular velocity]。
    asset.write_root_velocity_to_sim(
        torch.cat(
            [
                base_lin_vel_w,
                base_ang_vel_w,
            ],
            dim=-1,
        ),
        env_ids=env_ids,
    )

    # 关节位置/速度来自参考初始状态，速度可按比例缩放。
    joint_pos = motion_ref_init_state.joint_pos
    joint_vel = motion_ref_init_state.joint_vel * dof_vel_ratio
    if randomize_joint_pos_range != (0.0, 0.0):
        # 对每个关节独立采样位置噪声。
        joint_pos_noise = math_utils.sample_uniform(
            randomize_joint_pos_range[0], randomize_joint_pos_range[1], joint_pos.shape, device=joint_pos.device
        )
        joint_pos += joint_pos_noise

    if reset_joint_pos_bounds is not None:
        lower_bounds, upper_bounds = reset_joint_pos_bounds
        if len(lower_bounds) != joint_pos.shape[-1] or len(upper_bounds) != joint_pos.shape[-1]:
            raise ValueError(
                "reset_joint_pos_bounds must have one lower and upper bound "
                f"per reference joint; got {len(lower_bounds)} and {len(upper_bounds)} "
                f"for {joint_pos.shape[-1]} joints."
            )
        joint_pos = torch.clamp(
            joint_pos,
            min=torch.tensor(lower_bounds, device=joint_pos.device, dtype=joint_pos.dtype),
            max=torch.tensor(upper_bounds, device=joint_pos.device, dtype=joint_pos.dtype),
        )

    # 写入关节状态。
    asset.write_joint_state_to_sim(
        joint_pos,
        joint_vel,
        env_ids=env_ids,
    )


def beyondmimic_bin_fail_counter_smoothing(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    curriculum_name: str,
):
    """将当前失败计数按 EMA 融合进 BeyondMimic 课程项的历史失败计数。"""
    # 从 curriculum manager 中取出对应 term 实例。
    curriculum: BeyondMimicAdaptiveWeighting = env.curriculum_manager._term_cfgs[
        env.curriculum_manager._term_names.index(curriculum_name)
    ].func

    # 历史计数 = (1 - alpha) * 历史计数 + alpha * 当前失败计数。
    curriculum.motion_bin_fail_counter._concatenated_tensor.mul_(1 - curriculum.adaptive_alpha)
    curriculum.motion_bin_fail_counter._concatenated_tensor.add_(
        curriculum.adaptive_alpha * curriculum.current_motion_bin_fail_counter._concatenated_tensor
    )
    # 当前计数已被消费，清零等待下一轮 episode 结束事件累计。
    curriculum.current_motion_bin_fail_counter._concatenated_tensor.fill_(0)
