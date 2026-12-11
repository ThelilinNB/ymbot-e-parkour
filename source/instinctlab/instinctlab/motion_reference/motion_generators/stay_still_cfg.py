from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from isaaclab.utils import configclass

if TYPE_CHECKING:
    from collections.abc import Callable

import torch

from instinctlab.motion_reference.motion_reference_cfg import MotionBufferCfg

from .stay_still import StayStillMotion


@configclass
class StayStillMotionCfg(MotionBufferCfg):
    """静止参考 motion 生成器配置。

    该生成器不读取离线文件，而是根据机器人当前/记录的静止姿态生成“保持不动”的参考。
    """

    # 使用 StayStillMotion 作为具体 buffer 类。
    class_type: type = StayStillMotion

    pseudo_num_trajectories: int = 1
    """伪轨迹数量。

    MotionReferenceManager 会按各 buffer 轨迹数比例分配环境，因此生成式 buffer
    也需要提供一个虚拟轨迹数。
    """

    mark_base_rest_pose_time: float | tuple[float, float] = 0.1
    """记录静止姿态的时间点或时间窗口。

    在该时间之前/窗口内使用机器人当前状态，并把它存为 rest pose；之后使用
    已记录的 rest pose 作为参考。
    """

    resting_pose_spawn_height_offset: float = 0.8
    """reset 到静止姿态时额外加的 base 高度，避免初始穿地。"""

    buffer_device: Literal["cpu", "output_device"] = "cpu"
    """motion buffer 存储设备。"""
