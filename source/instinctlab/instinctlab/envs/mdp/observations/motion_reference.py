from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

    from instinctlab.motion_reference import MotionReferenceManager


def reference_progress(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
) -> torch.Tensor:
    """The progress of the reference motion, from 0 to 1.
    Return shape: (num_envs, 1)
    """
    motion_reference: MotionReferenceManager = env.scene[asset_cfg.name]
    # complete_motion_lengths 为 motion reference 管理器里每个环境对应的参考动作总时长。
    motion_length = motion_reference.complete_motion_lengths
    # episode_length_buf 记录当前 episode 已执行的步数；乘以 step_dt 得到实际时间。
    timestamp = env.episode_length_buf if hasattr(env, "episode_length_buf") else torch.zeros_like(motion_length)
    timestamp *= env.step_dt
    # 归一化进度：当前时间 / 参考动作总时长，得到 [0, 1] 区间。
    return (timestamp / motion_length).unsqueeze(-1)


def time_from_reference_update(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    multi_frames: bool = False,
    current_state_mask_at_last: bool = False,
) -> torch.Tensor:
    """Time from the last reference refresh.
    Args:
        multi_frames: whether to expand the last dimension to meet the (N, T, D) shape.
        current_state_mask_at_last: whether to append the current state mask at the last frame, which is
            an all-trues mask. Only effective in multi_frames mode.
    """
    motion_reference: MotionReferenceManager = env.scene[asset_cfg.name]
    # time_passed_from_update 表示从 motion reference 最近一次刷新（update）到现在经过的时间（秒）。
    return_ = motion_reference.time_passed_from_update.unsqueeze(-1)
    if multi_frames:
        # 将单帧时间值扩展到与参考轨迹帧数一致的时间序列维度。
        # 这在序列模型中常用，令输出形状变为 (num_envs, num_frames, 1)。
        return_ = return_.unsqueeze(-1).expand(-1, motion_reference.cfg.num_frames, -1)
        if current_state_mask_at_last:
            # 额外追加一个当前状态帧的占位值（全 0），通常用于表示“当前状态在序列末端”。
            return_ = torch.cat(
                [
                    return_,
                    torch.zeros_like(return_[:, -1:], dtype=torch.float32),
                ],
                dim=1,
            )
    return return_


def ref_frame_interval(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference")
) -> torch.Tensor:
    """A legacy reference time observation.
    Combing motion frame interval (s) and the time to target frame
    """
    motion_reference: MotionReferenceManager = env.scene[asset_cfg.name]
    # time_to_target_frame 表示参考轨迹当前帧到目标帧的时间间隔。
    frame_interval = motion_reference.data.time_to_target_frame[..., :1]
    time_from_reference_update = motion_reference.time_passed_from_update.unsqueeze(-1)
    # 剩余时间 = 目标帧时间间隔 - 已经过的时间。
    time_to_target = frame_interval - time_from_reference_update
    # 这里返回两个值：当前帧间隔和到目标帧的剩余时间。
    # 注意：由于 motion reference 设计，这个剩余时间可能会变为负值。
    return torch.cat(
        [
            frame_interval,
            # I know this value start from frame_interval to negative values...
            # It is not designed well in the isaacgym version.
            time_to_target,
        ],
        dim=-1,
    )  # (num_envs, 2)


def motion_reference_mask(
    env: ManagerBasedEnv,
    data_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    current_state_mask_at_last: bool = False,
) -> torch.Tensor:
    """
    Args:
        current_state_mask_at_last: whether to append the current state mask at the last frame, which is
            an all-trues mask.
    """
    motion_reference: MotionReferenceManager = env.scene[asset_cfg.name]
    # 动态获取 motion reference 缓存中的某种参考数据，通常形状为 (num_envs, num_frames, D)。
    return_ = getattr(motion_reference.data, data_name).to(torch.float32)  # (num_envs, num_frames, D)
    # 如果需要，将当前状态掩码追加到时序末尾，方便后续网络区分当前状态与历史参考。
    if current_state_mask_at_last:
        return_ = torch.cat(
            [
                return_,
                torch.ones_like(return_[:, -1:], dtype=torch.float32),
            ],
            dim=1,
        )
    return return_


def pose_ref_mask(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    current_state_mask_at_last: bool = False,
) -> torch.Tensor:
    """
    Args:
        current_state_mask_at_last: whether to append the current state mask at the last frame, which is
            an all-trues mask.
    """
    motion_reference: MotionReferenceManager = env.scene[asset_cfg.name]
    # 将多个基础位置/方向掩码拼接成一个联合张量，每一维表示一种参考状态是否有效。
    # base_pos_plane_mask: 基座位置在平面内是否有效
    # base_pos_height_mask: 基座高度是否有效
    # base_orientation_mask: 基座姿态是否有效
    # base_heading_mask: 基座航向是否有效
    return_ = torch.stack(
        [
            motion_reference.data.base_pos_plane_mask,
            motion_reference.data.base_pos_height_mask,
            motion_reference.data.base_orientation_mask,
            motion_reference.data.base_heading_mask,
        ],
        dim=-1,
    ).to(
        torch.float
    )  # (num_envs, num_frames, 4)
    if current_state_mask_at_last:
        # 当前状态掩码追加为 1，表明序列末尾的当前状态是有效的。
        return_ = torch.cat(
            [
                return_,
                torch.ones_like(return_[:, -1:], dtype=torch.float32),
            ],
            dim=1,
        )
    return return_


def pose_ref_mask_legacy(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference")
) -> torch.Tensor:
    motion_reference: MotionReferenceManager = env.scene[asset_cfg.name]
    return torch.stack(
        [
            motion_reference.data.base_pos_plane_mask,
            motion_reference.data.base_pos_height_mask,
            motion_reference.data.base_orientation_mask & motion_reference.data.base_heading_mask,
        ],
        dim=-1,
    ).to(
        torch.float
    )  # (num_envs, num_frames, 3)
