from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal, Sequence

from isaaclab.utils import configclass

if TYPE_CHECKING:
    from collections.abc import Callable

import torch

from instinctlab.motion_reference.motion_reference_cfg import MotionBufferCfg

from .amass_motion import AmassMotion


@configclass
class AmassMotionCfg(MotionBufferCfg):
    """AMASS 格式动作数据的 motion buffer 配置。"""

    # 实例化时使用 AmassMotion loader。
    class_type: type = AmassMotion

    path: str = MISSING  # type: ignore
    """动作数据集根目录路径。"""

    supported_file_endings: Sequence[str] = ["poses.npz", "stageii.npz", "retargetted.npz", "retargeted.npz"]
    """支持扫描的文件后缀。

    At initialization stage, AmassMotion will walk through `cfg.path` and collect all files ending with
    `supported_file_endings`
    """

    skip_frames: int = 0
    """读取 motion 时跳帧数量。

    The data frequency loaded will be
    (1 + skip_frames) * motion_data_frequency.
    """

    motion_interpolate_func: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
    """可选的 motion 插值函数。

    Considering the possible framerate mismatch between the motion data and RL environment, the function will interpolate the motion data to
    the desired framerate.
    Args:
        - root_trans: the root translation of the motion data. Shape is (N, 3)
        - root_quat: the root rotation of the motion data. Shape is (N, 4)
        - joint_pos: the joint rotation of the motion data. Shape is (N, num_joints)
        - source_framerate: the framerate of the motion data. float scalar
        - target_framerate: the framerate of the RL environment. float scalar
    Returns:
        - root_trans: the root translation of the motion data. Shape is (N, 3)
        - root_quat: the root rotation of the motion data. Shape is (N, 4)
        - joint_pos: the joint rotation of the motion data. Shape is (N, num_joints)
    """

    motion_target_framerate: float = 50.0
    """插值后的目标帧率。

    The motion data will be interpolated to this framerate if the interpolate func is provided.
    """

    velocity_estimation_method: Literal["frontward", "backward", "frontbackward", None] = "frontward"
    """从位置/四元数估计速度的方法。

    - "frontward": use the frontward difference to estimate the velocity.
    - "backward": use the backward difference to estimate the velocity.
    - "frontbackward": use both frontward and backward difference to estimate the velocity.
    """

    retargetting_func: Callable[..., tuple[torch.Tensor, torch.Tensor]] | type | None = None
    """SMPL 到目标机器人关节空间的重定向函数。

        If None, assuming the motion data is already in the robot model's form,
        and must be a .npz file with "dof_pos", "poses", "mocap_framerate" keys at least.
    """

    retargetting_func_kwargs: dict[str, object] = {}
    """传给 retargetting_func 的关键字参数。"""

    filtered_motion_selection_filepath: str | None = None
    """过滤后的 motion 文件列表 YAML 路径，与 subset_selection 互斥。

    The YAML file should be in the following structure:
    selected_files:
        - motion2_retargeted.npz
        - motion4_retargeted.npz
    weights:
        - 1.0
        - 1.0
    The weights are optional.
        If provided, the number of weights should be the same as the number of selected files.
        If not provided, all motions will be assigned equal weights.
    """

    subset_selection: dict[str, list[str]] | None = None
    """只加载数据集中的某些 subset/subject，与 filtered_motion_selection_filepath 互斥。

        For example a subset of CMU dataset among the whole AMASS dataset.
        (Exclusive with `filtered_motion_file_list`)
    """

    motion_start_from_middle_range: tuple[float, float] | list[float] = (0.0, 0.0)
    """episode 从 motion 中间开始的比例范围。

    例如 (0.0, 0.5) 表示起始时间最多采样到 motion 前半段。
    """

    env_starting_stub_sampling_strategy: Literal["independent", "concat_motion_bins"] = "independent"
    """为环境采样 motion 起点的方法。

    - "independent": sample the motion file id and start time independently.
    - "concat_motion_bins": suppose we have the concatenated motion bins for all motions in this buffer, we sample which
        bin to use as if all motions are concatenated into a single motion.
    """

    motion_start_height_offset: float = 0.0
    """reset 初始高度额外抬升量，用于减少穿地。
    """

    buffer_device: Literal["cpu", "output_device"] = "output_device"
    """motion 数据缓存设备；output_device 通常是仿真/训练设备。"""

    motion_bin_length_s: float | None = None
    """motion bin 的时间长度，单位秒。

    The length of each bin (segment) in each of the motion files, in seconds. To manipulate the sampled starting point
    when resetting the env. If assigned, the motion_start_from_middle_range will be equal to (0.0, 1.0).
    """

    ensure_link_below_zero_ground: bool = True
    """reset 时若有 link 低于 z=0，是否整体抬高 base，避免初始穿地。"""
