from __future__ import annotations

import inspect
import os
import pickle as pkl
import yaml
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

from instinctlab.motion_reference import MotionReferenceData, MotionReferenceState, MotionSequence
from instinctlab.motion_reference.motion_buffer import MotionBuffer
from instinctlab.motion_reference.utils import estimate_angular_velocity, estimate_velocity
from instinctlab.utils.torch import ConcatBatchTensor

if TYPE_CHECKING:
    from .amass_motion_cfg import AmassMotionCfg

import numpy as np
import torch
import torch.multiprocessing as mp
from typing import Sequence

import pytorch_kinematics as pk
import warp as wp


@wp.kernel
def sample_bin_kernel(
    motion_ids: wp.array(dtype=wp.int32),  # type: ignore
    batch_starts: wp.array(dtype=wp.int32),  # type: ignore
    batch_sizes: wp.array(dtype=wp.int32),  # type: ignore
    cdf: wp.array(dtype=wp.float32),  # type: ignore
    output: wp.array(dtype=wp.float32),  # type: ignore
    bin_length_s: wp.float32,
    seed: wp.int32,
):
    # 每个线程为一个 env/assigned_id 采样一个 motion bin 起始时间。
    tid = wp.tid()
    # 用 seed + tid 初始化随机状态，保证每个 env 随机数不同。
    state = wp.rand_init(seed + tid)
    # 当前 env 已经采到的 motion id。
    motion = motion_ids[tid]
    # 该 motion 在拼接 CDF 中的起点和 bin 数量。
    start = batch_starts[motion]
    size = batch_sizes[motion]

    # 当前 motion 内部 CDF 的总权重。
    total = cdf[start + size - 1]
    if total == wp.float(0.0):
        # 如果该 motion 所有 bin 权重都为 0，则退化到起始时间 0。
        output[tid] = wp.float(0.0)
        return
    # 在 [0, total] 上采样一个随机数，用二分查找反推 bin。
    u = wp.randf(state, wp.float(0.0), total)

    # 二分查找 CDF 中第一个 >= u 的 bin。
    low = int(0)
    high = size - 1
    while low < high:
        mid = (low + high) // 2
        if cdf[start + mid] < u:
            low = mid + 1
        else:
            high = mid
    selected = low

    # 在选中的 bin 内再均匀采一个小数偏移，得到连续起始时间。
    bin_idx = wp.float(selected) + wp.randf(state, wp.float(0.0), wp.float(1.0))
    output[tid] = bin_idx * bin_length_s


def sample_start_times(
    motion_ids: torch.Tensor,
    motion_bin_weights: ConcatBatchTensor,
    buffer_device: torch.device,
    motion_bin_length_s: float | None,
) -> torch.Tensor:
    """按每条 motion 的 bin 权重采样起始时间。"""
    if motion_bin_length_s is None:
        raise ValueError("motion_bin_length_s must be provided")

    # 每个 assigned env 需要采一个 start time。
    num_assign = len(motion_ids)
    temp_starts = torch.empty(num_assign, dtype=torch.float32, device=buffer_device)

    # ConcatBatchTensor 中所有 motion bin 权重是拼接存储的；先构造每个 motion 内部 CDF。
    global_cum = torch.cumsum(motion_bin_weights._concatenated_tensor, dim=0)
    prev_ends = motion_bin_weights._batch_starts[1:] - 1
    segment_offsets_values = torch.cat([torch.tensor([0.0], device=global_cum.device), global_cum[prev_ends]])
    segment_lengths = motion_bin_weights._batch_sizes
    offsets = torch.repeat_interleave(segment_offsets_values, segment_lengths)
    # flat_cdf 是每个 motion 内部从 0 开始累计的 CDF，而不是全局 CDF。
    flat_cdf = global_cum - offsets

    # 用 warp kernel 并行采样。
    wp.launch(
        kernel=sample_bin_kernel,
        dim=num_assign,
        inputs=[
            wp.from_torch(motion_ids.to(torch.int32), dtype=wp.int32),  # type: ignore
            wp.from_torch(motion_bin_weights._batch_starts.to(torch.int32), dtype=wp.int32),  # type: ignore
            wp.from_torch(motion_bin_weights._batch_sizes.to(torch.int32), dtype=wp.int32),  # type: ignore
            wp.from_torch(flat_cdf, dtype=wp.float32),  # type: ignore
            wp.from_torch(temp_starts, dtype=wp.float32),
            motion_bin_length_s,
            torch.randint(0, (1 << 31) - 1, (1,), device=buffer_device).item(),
        ],
        device=buffer_device,
    )

    return temp_starts


class AmassMotion(MotionBuffer):
    """AMASS/retargeted motion 文件 loader。

    它负责扫描 motion 文件、读取/重定向/插值/估计速度、将所有 motion 打包到
    ConcatBatchTensor，并在 reset 时为每个环境采样 motion id 和起始时间。

    Processing AMASS formatted file structure.
    NOTE: the indexing logic is as follows:
        self._env_buffer_selection: corresponding _motion_buffer index of each env
        self._buffer_motion_selection: the indices of the motion files to use in each motion buffer
    """

    cfg: AmassMotionCfg

    def __init__(
        self,
        cfg: AmassMotionCfg,
        *args,
        **kwargs,
    ):
        """Initialize the motion dataset.

        Args:
            cfg: The configuration parameters for the motion dataset.
            robot_chain: The pytorch_kinematics.Chain for computing positions for link_of_interests.
        """
        # 初始化 MotionBuffer 基类，保存 articulation view、FK 函数和关节限位等。
        super().__init__(cfg, *args, **kwargs)
        # output_device 是 manager/仿真使用的设备。
        self.output_device = self.device
        if self.cfg.buffer_device == "output_device":
            # motion 数据直接放在输出设备上，访问最快但占 GPU 显存。
            self.buffer_device = self.output_device
        else:
            # motion 数据放 CPU，节省显存但采样时需要搬运。
            self.buffer_device = torch.device("cpu")
        # 关节限位也同步到 buffer_device。
        self._joint_limits = self._joint_limits.to(self.buffer_device)
        # 扫描数据集文件列表并初始化 motion 权重。
        self._refresh_motion_file_list()
        # 准备 SMPL -> robot 的 retarget 函数。
        self._prepare_retargetting_func()

    """
    Properties.
    """

    @property
    def num_trajectories(self) -> int:
        """当前启用的 motion 文件数量。"""
        return len(self._all_motion_files)

    @property
    def complete_motion_lengths(self) -> torch.Tensor:
        """每个 assigned env 当前 motion 的完整时长，单位秒。"""
        return (
            self._all_motion_sequences.buffer_length[self._assigned_env_motion_selection[:]]
            / self._all_motion_sequences.framerate[self._assigned_env_motion_selection[:]]
        )

    @property
    def assigned_motion_lengths(self) -> torch.Tensor:
        """每个 assigned env 从当前起始时间到 motion 结束的剩余时长。"""
        return (
            (
                self._all_motion_sequences.buffer_length[self._assigned_env_motion_selection]
                / self._all_motion_sequences.framerate[self._assigned_env_motion_selection]
            )
            - self._motion_buffer_start_time_s
        ).to(self.output_device)

    """
    Operations.
    """

    def enable_trajectories(self, traj_ids: torch.Tensor | slice | None = None) -> None:
        """启用轨迹子集并加载对应 motion 序列。"""
        if not traj_ids is None:
            # 多进程切分时只保留当前进程负责的 motion 文件。
            if isinstance(traj_ids, torch.Tensor):
                self._all_motion_files = [self._all_motion_files[i] for i in traj_ids]
            elif isinstance(traj_ids, slice):
                self._all_motion_files = self._all_motion_files[traj_ids]
            # motion 权重也要同步切分。
            self._motion_weights = self._motion_weights[traj_ids].to(self.buffer_device)
        # 将启用的所有 motion 读入内存/拼接 buffer。
        self._load_motion_sequences()
        if self.cfg.motion_bin_length_s is not None:
            # 如果启用 motion bin 采样，则初始化每条 motion 的 bin 权重。
            self._init_motion_bin_weights()

    def set_env_ids_assignments(self, env_ids):
        """设置当前 buffer 负责的 env slice，并为这些 env 初始化 motion 采样状态。"""
        return_ = super().set_env_ids_assignments(env_ids)

        # 初始化/采样每个 assigned env 的 motion id 和起始时间。
        self._sample_assigned_env_starting_stub()

        return return_

    def reset(self, env_ids: Sequence[int] | torch.Tensor, symmetric_augmentation_mask_buffer: torch.Tensor) -> None:
        """reset 指定 env 的 motion 起点，并随机采样是否做对称增强。"""
        # 为这些环境重新采样 motion id 和 start time。
        self._sample_assigned_env_starting_stub(env_ids)
        # AMASS motion 默认都支持左右镜像增强，因此为每个 env 随机采 0/1。
        symmetric_augmentation_mask_buffer[env_ids] = torch.randint(
            0,
            2,
            (len(env_ids),),
            device=self.output_device,
            dtype=torch.bool,
        )

    def fill_init_reference_state(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        env_origins: torch.Tensor,
        state_buffer: MotionReferenceState,
    ) -> None:
        """填充 reset 时使用的一帧初始参考状态。"""
        assert self.env_ids_is_assigned(env_ids).all(), "The env_ids should be assigned to this motion buffer."
        # 全局 env id 转当前 buffer 内部 assigned id。
        assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)

        # 起始时间（秒）乘以 motion framerate，得到初始帧索引。
        frame_selection = torch.floor(
            self._motion_buffer_start_time_s[assigned_ids]
            * self._all_motion_sequences.framerate[self._assigned_env_motion_selection[assigned_ids]]
        ).to(torch.long)

        # 根据每个 env 当前采到的 motion id 和帧索引，读取 root pose/vel 与 joint state。
        base_pos_w = self._all_motion_sequences.base_pos_w[
            self._assigned_env_motion_selection[assigned_ids], frame_selection
        ]
        base_quat_w = self._all_motion_sequences.base_quat_w[
            self._assigned_env_motion_selection[assigned_ids], frame_selection
        ]

        base_lin_vel_w = self._all_motion_sequences.base_lin_vel_w[
            self._assigned_env_motion_selection[assigned_ids], frame_selection
        ]
        base_ang_vel_w = self._all_motion_sequences.base_ang_vel_w[
            self._assigned_env_motion_selection[assigned_ids], frame_selection
        ]

        joint_pos = self._all_motion_sequences.joint_pos[
            self._assigned_env_motion_selection[assigned_ids], frame_selection
        ]

        joint_vel = self._all_motion_sequences.joint_vel[
            self._assigned_env_motion_selection[assigned_ids], frame_selection
        ]

        # 加上 env origin，使 motion 坐标落到对应仿真环境原点。
        base_pos_w += self._get_motion_based_origin(env_origins, env_ids)

        # 检查初始帧是否有任意 link 低于地面。
        if self.cfg.ensure_link_below_zero_ground:
            link_pos_w = self._all_motion_sequences.link_pos_w[
                self._assigned_env_motion_selection[assigned_ids], frame_selection
            ].to(self.output_device)
            min_link_height = link_pos_w[..., 2].min(dim=-1).values
            if (min_link_height < 0).any():
                # 如果有 link 穿地，则整体抬高 base。
                base_pos_w[..., 2] += -min_link_height
        # 额外加配置的起始高度偏移。
        base_pos_w[..., 2] += self.cfg.motion_start_height_offset

        # 写入 manager 提供的 MotionReferenceState buffer。
        state_buffer.joint_pos[env_ids] = joint_pos.to(self.output_device)
        state_buffer.joint_vel[env_ids] = joint_vel.to(self.output_device)
        state_buffer.base_pos_w[env_ids] = base_pos_w.to(self.output_device)
        state_buffer.base_quat_w[env_ids] = base_quat_w.to(self.output_device)
        state_buffer.base_lin_vel_w[env_ids] = base_lin_vel_w.to(self.output_device)
        state_buffer.base_ang_vel_w[env_ids] = base_ang_vel_w.to(self.output_device)

    def fill_motion_data(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        sample_timestamp: torch.Tensor,
        env_origins: torch.Tensor,
        data_buffer: MotionReferenceData,
    ) -> None:
        """按采样时间填充未来参考帧数据。"""
        # 全局 env id 映射到当前 buffer 内部 assigned id。
        assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)

        # 计算每个 env、每个未来帧对应 motion 文件中的帧索引。
        frame_selections = torch.round(
            (self._motion_buffer_start_time_s[assigned_ids].unsqueeze(-1) + sample_timestamp.to(self.buffer_device))
            * self._all_motion_sequences.framerate[self._assigned_env_motion_selection[assigned_ids]].unsqueeze(-1)
        )  # shape [len(env_ids), num_frames]

        # 判断采样帧是否超出 motion 长度；超出则 validity=False。
        data_buffer.validity[env_ids] = (
            (
                frame_selections
                < self._all_motion_sequences.buffer_length[self._assigned_env_motion_selection[assigned_ids]].unsqueeze(
                    -1
                )
            )
            .to(torch.bool)
            .to(self.output_device)
        )
        # 对无效帧，实际读取最后一帧以避免索引越界；validity 会告诉下游不要使用。
        frame_selections = torch.where(
            data_buffer.validity[env_ids].to(self.buffer_device),
            frame_selections,
            self._all_motion_sequences.buffer_length[self._assigned_env_motion_selection[assigned_ids]].unsqueeze(-1)
            - 1,
        ).to(torch.long)

        # 将 (env, frame) 展平，方便从 ConcatBatchTensor 中批量索引。
        assigned_ids_across_frame = assigned_ids.unsqueeze(-1).repeat(
            1, frame_selections.shape[1]
        )  # shape [len(env_ids), num_frames]
        assigned_ids_across_frame_ = assigned_ids_across_frame.flatten()
        frame_selections_ = frame_selections.flatten()

        # 写入关节位置/速度参考。
        data_buffer.joint_pos[env_ids] = (
            self._all_motion_sequences.joint_pos[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.joint_pos.shape[1:])
            .to(self.output_device)
        )
        data_buffer.joint_vel[env_ids] = (
            self._all_motion_sequences.joint_vel[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.joint_vel.shape[1:])
            .to(self.output_device)
        )
        # 写入 base 坐标系下 link 位置/姿态参考。
        data_buffer.link_pos_b[env_ids] = (
            self._all_motion_sequences.link_pos_b[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.link_pos_b.shape[1:])
            .to(self.output_device)
        )
        data_buffer.link_quat_b[env_ids] = (
            self._all_motion_sequences.link_quat_b[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.link_quat_b.shape[1:])
            .to(self.output_device)
        )
        data_buffer.link_pos_w[env_ids] = (
            self._all_motion_sequences.link_pos_w[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.link_pos_w.shape[1:])
            .to(self.output_device)
        )
        data_buffer.link_quat_w[env_ids] = (
            self._all_motion_sequences.link_quat_w[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.link_quat_w.shape[1:])
            .to(self.output_device)
        )
        # 写入 base 坐标系下 link 线速度/角速度参考。
        data_buffer.link_lin_vel_b[env_ids] = (
            self._all_motion_sequences.link_lin_vel_b[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.link_lin_vel_b.shape[1:])
            .to(self.output_device)
        )
        data_buffer.link_ang_vel_b[env_ids] = (
            self._all_motion_sequences.link_ang_vel_b[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.link_ang_vel_b.shape[1:])
            .to(self.output_device)
        )
        # 写入世界坐标系下 link 线速度/角速度参考。
        data_buffer.link_lin_vel_w[env_ids] = (
            self._all_motion_sequences.link_lin_vel_w[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.link_lin_vel_w.shape[1:])
            .to(self.output_device)
        )
        data_buffer.link_ang_vel_w[env_ids] = (
            self._all_motion_sequences.link_ang_vel_w[
                self._assigned_env_motion_selection[assigned_ids_across_frame_],
                frame_selections_,
            ]
            .reshape(len(env_ids), *data_buffer.link_ang_vel_w.shape[1:])
            .to(self.output_device)
        )

        # 读取 base 世界系位置/速度/姿态。
        base_pos_w = self._all_motion_sequences.base_pos_w[
            self._assigned_env_motion_selection[assigned_ids_across_frame_],
            frame_selections_,
        ].reshape(len(env_ids), frame_selections.shape[1], 3)
        base_lin_vel_w = self._all_motion_sequences.base_lin_vel_w[
            self._assigned_env_motion_selection[assigned_ids_across_frame_],
            frame_selections_,
        ].reshape(len(env_ids), frame_selections.shape[1], 3)
        base_quat_w = self._all_motion_sequences.base_quat_w[
            self._assigned_env_motion_selection[assigned_ids_across_frame_],
            frame_selections_,
        ].reshape(len(env_ids), frame_selections.shape[1], 4)
        base_ang_vel_w = self._all_motion_sequences.base_ang_vel_w[
            self._assigned_env_motion_selection[assigned_ids_across_frame_],
            frame_selections_,
        ].reshape(len(env_ids), frame_selections.shape[1], 3)
        # 写入输出 buffer。
        data_buffer.base_pos_w[env_ids] = base_pos_w.to(self.output_device)
        data_buffer.base_lin_vel_w[env_ids] = base_lin_vel_w.to(self.output_device)
        data_buffer.base_quat_w[env_ids] = base_quat_w.to(self.output_device)
        data_buffer.base_ang_vel_w[env_ids] = base_ang_vel_w.to(self.output_device)

        # base_pos_w 和 link_pos_w 需要加 env origin，落到每个仿真环境自己的世界位置。
        data_buffer.base_pos_w[env_ids] += self._get_motion_based_origin(env_origins, env_ids).unsqueeze(
            1
        )  # avoiding inplace operation
        data_buffer.link_pos_w[env_ids] += (
            self._get_motion_based_origin(env_origins, env_ids).unsqueeze(1).unsqueeze(1)
        )  # avoiding inplace operation

    def get_current_motion_identifiers(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> list[str]:
        """获取每个 env 当前采样 motion 的文件路径标识。

        Args:
            env_ids: The env IDs to get the motion identifiers for.
        Returns:
            A list of motion identifiers for each env.
        """
        if env_ids is None:
            # 返回当前 buffer 所有 assigned env 的 motion 文件路径。
            return [self._all_motion_files[i] for i in self._assigned_env_motion_selection]
        else:
            # 只返回指定 env 的 motion 文件路径。
            assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)
            return [self._all_motion_files[i] for i in self._assigned_env_motion_selection[assigned_ids]]

    def get_current_motion_weights(self, env_ids=None):
        """获取指定 env 当前 motion 的采样权重。"""
        # env_ids 不为空时先转成当前 buffer 的局部 assigned ids。
        assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device) if env_ids is not None else None
        if not hasattr(self, "_motion_weights"):
            # 若子类没有 motion_weights，则使用基类默认全 1。
            return super().get_current_motion_weights(env_ids)
        else:
            # 根据每个 assigned env 当前选择的 motion id 查询权重。
            return self._motion_weights[self._assigned_env_motion_selection[assigned_ids]]

    def update_motion_weights(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        weight_ratio: float | torch.Tensor = 1.0,
    ) -> None:
        """更新 motion 文件采样权重。

        通常由 curriculum 根据某些 env 的成功/失败来提高或降低对应 motion 权重。

        ## Args:
            - env_ids: The environment IDs that should be updated. If None, update all envs.
        """
        if not hasattr(self, "_motion_weights"):
            # 没有显式权重则交给基类。
            return super().update_motion_weights(env_ids, weight_ratio)
        if env_ids is not None:
            # 全局 env id 转局部 assigned id。
            env_ids = self.env_ids_to_assigned_ids(env_ids)
        # 对这些 env 当前使用的 motion 权重乘以 ratio。
        self._motion_weights[self._assigned_env_motion_selection[env_ids]] *= weight_ratio
        # 权重不能为负，并重新归一化成概率分布。
        self._motion_weights = torch.clamp(self._motion_weights, min=0.0)
        self._motion_weights /= self._motion_weights.sum()

    """
    Internal helper functions (for loading motion files and calling retargetting functions).
    """

    def _init_motion_weights(self, motion_weights: torch.Tensor | None = None) -> None:
        """初始化每个 motion 文件的采样权重。"""
        # 如果 YAML 提供了权重，则使用 YAML 权重。
        if motion_weights is not None:
            self._motion_weights = torch.tensor(
                motion_weights,
                device=self.buffer_device,
                dtype=torch.float,
            )
        else:
            # 否则所有 motion 等概率采样。
            self._motion_weights = torch.ones(
                len(self._all_motion_files),
                device=self.buffer_device,
                dtype=torch.float,
            )

        # 文件数量必须与权重数量一致。
        assert len(self._all_motion_files) == len(self._motion_weights), (
            "The number of motion files and motion weights should be the same."
            f"Got {len(self._all_motion_files)} motion files and {len(self._motion_weights)} motion weights."
        )

    def _init_motion_bin_weights(self) -> None:
        """初始化每条 motion 内部的时间 bin 采样权重。"""
        print("Initializing motion bin weights motion_start_from_middle_range is disabled.")
        # 每条 motion 按 motion_bin_length_s 切成若干时间段。
        num_motion_bins = torch.floor(
            (self._all_motion_sequences.buffer_length / self._all_motion_sequences.framerate).to(self.buffer_device)
            / self.cfg.motion_bin_length_s
        ).to(torch.long)
        # 用 ConcatBatchTensor 存储不同 motion 的变长 bin 权重。
        self._motion_bin_weights = ConcatBatchTensor(
            batch_sizes=num_motion_bins,  # type: ignore
            data_shape=tuple(),
            device=self.buffer_device,
        )
        for motion_idx in range(len(self._all_motion_files)):
            # 初始每条 motion 内部的 bin 等概率。
            motion_bin_probability = torch.ones(
                num_motion_bins[motion_idx],  # type: ignore
                device=self.buffer_device,
                dtype=torch.float,
            )
            motion_bin_probability /= motion_bin_probability.sum()
            self._motion_bin_weights[motion_idx] = motion_bin_probability

    def _refresh_motion_file_list(self):
        """从文件系统刷新 motion 文件列表和采样权重。"""
        # 如果提供 filtered_motion_selection_filepath，则只加载 YAML 中列出的文件。
        if self.cfg.filtered_motion_selection_filepath is not None:
            if self.cfg.subset_selection is not None:
                # 两种筛选方式互斥，优先使用 filtered 文件列表。
                print("Warning: subset_selection is ignored when filtered_motion_files is provided.")
            with open(self.cfg.filtered_motion_selection_filepath) as f:
                yaml_data = yaml.safe_load(f)
            all_motion_files = yaml_data["selected_files"]
            for i, motion_file in enumerate(all_motion_files):
                all_motion_files[i] = os.path.join(self.cfg.path, motion_file)
        elif self.cfg.subset_selection is not None:
            # subset_selection 用于只加载某些 AMASS subset/subject。
            all_motion_files = []
            for subset, subjects in self.cfg.subset_selection.items():
                if subjects is None:
                    # subjects=None 表示该 subset 下所有 subject。
                    subjects = os.listdir(os.path.join(self.cfg.path, subset))
                for subject in subjects:
                    for root, _, files in os.walk(os.path.join(self.cfg.path, subset, subject)):
                        for file in files:
                            for endings in self.cfg.supported_file_endings:
                                if file.endswith(endings):
                                    all_motion_files.append(os.path.join(root, file))
        else:
            # 默认递归扫描 cfg.path 下所有支持后缀的文件。
            all_motion_files = []
            for root, _, files in os.walk(self.cfg.path, followlinks=True):
                for file in files:
                    for endings in self.cfg.supported_file_endings:
                        if file.endswith(endings):
                            all_motion_files.append(os.path.join(root, file))
        self._all_motion_files: list[str] = all_motion_files

        # 调试时可手动覆盖 motion 文件列表；保留注释供开发者临时使用。
        # NOTE: mind the _motion_weights value.
        # self._all_motion_files = [
        #
        # 打印扫描结果并确保至少找到一个文件。
        print(f"[{self.__class__.__name__} Motion] {len(all_motion_files)} files found")
        assert len(self._all_motion_files) > 0, (
            "No motion files found. Please check the path."
            "The supported file are shown in the source code of this function."
        )

        # 如果 YAML 里有 motion_weights，则用它初始化；否则全等权重。
        self._init_motion_weights(yaml_data.get("motion_weights", None) if "yaml_data" in locals() else None)

    def _read_motion_file(self, motion_file_idx: int) -> MotionSequence:
        """根据文件后缀选择具体读取逻辑。"""
        # 当前 motion 文件完整路径。
        filepath = self._all_motion_files[motion_file_idx]
        if filepath.endswith("poses.npz") or filepath.endswith("stageii.npz"):
            # 原始 AMASS/SMPL 文件，需要 retarget。
            return self._read_amass_motion_file(filepath)
        elif filepath.endswith("retargetted.npz") or filepath.endswith("retargeted.npz"):
            # 已经 retarget 到机器人关节空间的文件。
            return self._read_retargetted_motion_file(filepath)
        else:
            raise ValueError(f"Unsupported file type: {filepath}")

    def _read_amass_motion_file(self, filepath: str) -> MotionSequence:
        """读取原始 AMASS motion 文件，并返回重定向后的 MotionSequence。"""
        # mmap_mode="r" 可以减少大文件一次性读入内存的压力。
        raw_data = np.load(filepath, mmap_mode="r")
        try:
            # 不同 AMASS 文件可能使用不同 key 命名帧率。
            framerate = raw_data["mocap_framerate"]
        except KeyError:
            framerate = raw_data["mocap_frame_rate"]
        # SMPL pose 和 root translation。
        poses = raw_data["poses"]
        # 转成 torch tensor，并放到 buffer_device。
        poses = torch.from_numpy(poses).to(dtype=torch.float, device=self.buffer_device)
        root_trans = torch.from_numpy(raw_data["trans"]).to(dtype=torch.float, device=self.buffer_device)
        # numpy scalar 转 python float。
        framerate = framerate.item()
        # 通过 retarget 函数构建机器人 motion sequence。
        return self._build_motion_sequence_from_smpl(poses, root_trans, framerate)

    def _read_retargetted_motion_file(self, filepath: str) -> MotionSequence:
        """读取已经重定向到目标机器人格式的 npz 文件。"""
        raw_data = np.load(filepath, mmap_mode="r", allow_pickle=True)
        # 读取帧率、关节名、关节位置、base 位姿。
        framerate = raw_data["framerate"].item()
        joint_names = (
            raw_data["joint_names"] if isinstance(raw_data["joint_names"], list) else raw_data["joint_names"].tolist()
        )
        joint_pos = torch.as_tensor(raw_data["joint_pos"], device=self.buffer_device, dtype=torch.float)
        root_trans = torch.as_tensor(raw_data["base_pos_w"], device=self.buffer_device, dtype=torch.float)
        root_quat = torch.as_tensor(raw_data["base_quat_w"], device=self.buffer_device, dtype=torch.float)

        # 将文件中的关节顺序重排到 Isaac articulation 的 DOF 顺序。
        retargetted_joints_to_output_joints_ids = [joint_names.index(j_name) for j_name in self.isaac_joint_names]
        joint_pos = joint_pos[:, retargetted_joints_to_output_joints_ids]

        # 打包成标准 MotionSequence。
        return self._pack_retargetted_motion_sequence(
            root_trans,
            root_quat,
            joint_pos,
            framerate,
        )

    def _build_motion_sequence_from_smpl(
        self, poses: torch.Tensor, root_trans: torch.Tensor, framerate: float
    ) -> MotionSequence:
        """从 SMPL pose/root translation 构建机器人 MotionSequence。"""
        # 可选跳帧以减少数据量，同时降低有效帧率。
        if self.cfg.skip_frames >= 1:
            nframes = poses.shape[0]
            sampling_frame_idxs = np.arange(0, nframes, int(self.cfg.skip_frames + 1)).astype(np.int32)
            framerate /= self.cfg.skip_frames + 1
            poses = poses[sampling_frame_idxs]
            root_trans = root_trans[sampling_frame_idxs]

        # 原始 SMPL 数据必须提供 retargetting_func 才能转成机器人关节角。
        assert self.retargetting_func is not None, "Retargetting function is not provided."
        # 按 SMPL-H/SMPL-X 约定取前 24 个关节的轴角姿态。
        smpl_poses = poses[:, : 24 * 3].reshape(-1, 24, 3)

        # 调用重定向函数，输出机器人 joint_pos 和 root pose。
        joint_pos, root_poses = self.retargetting_func(
            smpl_poses,
            root_trans,
            joint_names=self.isaac_joint_names,
            **self.cfg.retargetting_func_kwargs,
        )
        # root_poses 前 3 维是平移，后 4 维是四元数。
        root_trans, root_quat = root_poses[..., :3], root_poses[..., 3:]  # shape [num_frames, 7]

        return self._pack_retargetted_motion_sequence(
            root_trans,
            root_quat,
            joint_pos,
            framerate,
        )

    def _pack_retargetted_motion_sequence(
        self, root_trans: torch.Tensor, root_quat: torch.Tensor, joint_pos: torch.Tensor, framerate: float | int
    ):
        """把已重定向的 root/joint 序列打包成 MotionSequence。

        Args:
            - root_trans: shape [num_frames, 3]
            - root_quat: shape [num_frames, 4]
            - joint_pos: shape [num_frames, num_joints]
            - framerate: the framerate of the motion sequence
        """

        if self.cfg.motion_interpolate_func:
            # 若提供插值函数，则把 motion 重采样到目标帧率。
            root_trans, root_quat, joint_pos = self.cfg.motion_interpolate_func(
                root_trans, root_quat, joint_pos, framerate, self.cfg.motion_target_framerate
            )
            # 更新当前序列帧率。
            framerate = self.cfg.motion_target_framerate

        # 根据位置/四元数差分估计 joint_vel、base_lin_vel_w、base_ang_vel_w。
        if self.cfg.velocity_estimation_method is not None:
            # 关节速度估计。
            joint_vel = estimate_velocity(
                joint_pos.unsqueeze(0), 1 / framerate, self.cfg.velocity_estimation_method
            ).squeeze(0)
            # base 世界线速度估计。
            base_lin_vel_w = estimate_velocity(
                root_trans.unsqueeze(0), 1 / framerate, self.cfg.velocity_estimation_method
            ).squeeze(0)
            # base 世界角速度估计。
            base_ang_vel_w = estimate_angular_velocity(
                root_quat.unsqueeze(0), 1 / framerate, self.cfg.velocity_estimation_method
            ).squeeze(0)
        else:
            # 不估计速度时全部置零。
            joint_vel = torch.zeros_like(joint_pos)
            base_lin_vel_w = torch.zeros_like(root_trans)
            base_ang_vel_w = torch.zeros_like(root_trans)

        # 用 FK 从关节角计算关注 link 在 base 坐标系下的位姿。
        # TODO/NOTE: May lead to bugs if the links of interest is empty.
        link_pos_quat_b = self.forward_kinematics_func(joint_pos)  # [num_frames, num_links, 7]
        link_pos_b = link_pos_quat_b[..., :3]
        link_quat_b = link_pos_quat_b[..., 3:]
        # 将 link base 系位姿组合到世界系 root 位姿上，得到 link 世界系位姿。
        link_pos_w, link_quat_w = math_utils.combine_frame_transforms(
            root_trans.unsqueeze(1).expand(-1, link_pos_b.shape[1], -1),
            root_quat.unsqueeze(1).expand(-1, link_pos_b.shape[1], -1),
            link_pos_b,
            link_quat_b,
        )

        if self.cfg.velocity_estimation_method is not None:
            # 估计 link 在 base 坐标系下的线速度和角速度。
            link_lin_vel_b = estimate_velocity(
                link_pos_b.permute(1, 0, 2), 1 / framerate, self.cfg.velocity_estimation_method
            ).permute(1, 0, 2)
            link_ang_vel_b = estimate_angular_velocity(
                link_quat_b.permute(1, 0, 2), 1 / framerate, self.cfg.velocity_estimation_method
            ).permute(1, 0, 2)
            # 估计 link 在世界坐标系下的线速度和角速度。
            link_lin_vel_w = estimate_velocity(
                link_pos_w.permute(1, 0, 2), 1 / framerate, self.cfg.velocity_estimation_method
            ).permute(1, 0, 2)
            link_ang_vel_w = estimate_angular_velocity(
                link_quat_w.permute(1, 0, 2), 1 / framerate, self.cfg.velocity_estimation_method
            ).permute(1, 0, 2)
        else:
            # 不估计速度时，link 速度全部置零。
            link_lin_vel_b = torch.zeros_like(link_pos_b)
            link_ang_vel_b = torch.zeros_like(link_quat_b)
            link_lin_vel_w = torch.zeros_like(link_pos_w)
            link_ang_vel_w = torch.zeros_like(link_quat_w)

        # 统一返回 MotionSequence，后续会被 _load_motion_sequences 拼接存储。
        return MotionSequence(
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            base_pos_w=root_trans,
            base_lin_vel_w=base_lin_vel_w,
            base_quat_w=root_quat,
            base_ang_vel_w=base_ang_vel_w,
            link_pos_b=link_pos_b,
            link_quat_b=link_quat_b,
            link_lin_vel_b=link_lin_vel_b,
            link_ang_vel_b=link_ang_vel_b,
            link_lin_vel_w=link_lin_vel_w,
            link_ang_vel_w=link_ang_vel_w,
            link_pos_w=link_pos_w,
            link_quat_w=link_quat_w,
            framerate=torch.as_tensor(framerate),
            buffer_length=torch.as_tensor(joint_pos.shape[0]),
        )

    def _prepare_retargetting_func(self):
        """准备 retargetting 函数或对象。"""
        # 记录 Isaac articulation 的 DOF 名称，retarget 需要输出同名关节。
        self.isaac_joint_names = self.articulation_view.shared_metatype.dof_names
        # print(f"[AMASS Motion] Retargetting to {self.isaac_joint_names}")
        if inspect.isclass(self.cfg.retargetting_func):
            # 如果配置给的是类，则实例化它。
            self.retargetting_func = self.cfg.retargetting_func(
                joint_names=self.isaac_joint_names,
                device=self.buffer_device,
                **self.cfg.retargetting_func_kwargs,
            )
        else:
            # 如果配置给的是函数或 None，则直接保存。
            self.retargetting_func = self.cfg.retargetting_func

    def _load_motion_sequences(self):
        """读取所有启用 motion 文件，并拼接成便于快速索引的内存 buffer。"""
        # 首次加载时直接把所有 motion 文件读入内存。
        # TODO: use multiprocessing to load the motion files
        print(f"[AMASS Motion] Loading motion files, should be {len(self._all_motion_files)} in total...")
        all_motion_sequences = list(map(self._read_motion_file, range(len(self._all_motion_files))))
        print(f"[AMASS Motion] All {len(all_motion_sequences)} motion files loaded.")

        # 将所有 MotionSequence 填进一个拼接 tensor buffer，以加速运行时索引。
        # max_buffer_length = max([int(motion.buffer_length) for motion in all_motion_sequences])
        # self._all_motion_sequences = MotionSequence.make_empty(
        #     len(all_motion_sequences),
        #     max_buffer_length,
        #     num_joints=self.articulation_view.max_dofs,
        #     num_links=self.num_link_to_ref,
        #     device=self.buffer_device,
        # )
        # 打印长度统计，便于确认数据集是否加载正常。
        print(
            "[AMASS Motion] buffer lengths statistics:"
            f" mean: {np.array([motion.buffer_length for motion in all_motion_sequences]).mean()},"
            f" max: {np.array([motion.buffer_length for motion in all_motion_sequences]).max()},"
            f" min: {np.array([motion.buffer_length for motion in all_motion_sequences]).min()},"
        )
        # 创建变长拼接 batch buffer。
        self._all_motion_sequences = MotionSequence.make_emtpy_concat_batch(
            buffer_lengths=[int(motion.buffer_length) for motion in all_motion_sequences],
            num_joints=self.articulation_view.max_dofs,
            num_links=self.num_link_to_ref,
            device=self.buffer_device,
        )
        for i, motion in enumerate(all_motion_sequences):
            # 逐个字段写入拼接 buffer 的第 i 条 motion。
            for attr in self._all_motion_sequences.attrs_with_frame_dim:
                getattr(self._all_motion_sequences, attr)[i, : motion.buffer_length] = getattr(motion, attr)
            for attr in self._all_motion_sequences.attrs_only_batch_dim:
                getattr(self._all_motion_sequences, attr)[i] = getattr(motion, attr)

    """
    Internal helper functions (for sampling motion files).
    """

    def _sample_assigned_env_starting_stub(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """为 assigned env 采样 motion id 和 motion 内起始时间。

        By stub, it means the necessary information to sample the motion data for the assigned envs.
        """

        # 第一次调用时创建每个 assigned env 的 motion 选择 buffer。
        if not hasattr(self, "_assigned_env_motion_selection"):
            self._assigned_env_motion_selection = torch.zeros(
                self.num_assigned_envs,
                dtype=torch.long,
                device=self.buffer_device,
            )
        if not hasattr(self, "_motion_buffer_start_time_s"):
            # 每个 assigned env 当前 episode 从 motion 的哪个时间点开始。
            self._motion_buffer_start_time_s = torch.zeros(
                self.num_assigned_envs,
                dtype=torch.float,
                device=self.buffer_device,
            )

        # 将全局 env_ids 映射到当前 buffer 的局部 assigned ids。
        assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)

        if self.cfg.env_starting_stub_sampling_strategy == "independent":
            # 独立采样 motion id 和起始时间。
            self._sample_assigned_env_motion_selection(assigned_ids)
            self._sample_env_motion_start_time(assigned_ids)
        elif self.cfg.env_starting_stub_sampling_strategy == "concat_motion_bins":
            # 把所有 motion bins 当成一个整体分布采样。
            self._sample_as_concat_motion_bins(assigned_ids)
        else:
            raise ValueError(
                f"Unsupported env starting stub sampling method: {self.cfg.env_starting_stub_sampling_strategy}"
            )

    def _sample_assigned_env_motion_selection(self, assigned_ids: Sequence[int] | torch.Tensor) -> None:
        """为指定 assigned env 重新采样 motion 文件 id。

        Resample the motion selection for the buffer, build the motion selection if not built.
        This samples the env_motion_selection independent from the start time.
        """
        if len(assigned_ids) == 0:
            # 没有环境需要重采样，直接返回。
            return
        # 按 motion_weights 多项式采样 motion id，允许有放回采样。
        self._assigned_env_motion_selection[assigned_ids] = torch.multinomial(
            self._motion_weights,
            len(assigned_ids),
            replacement=True,
        ).to(self.buffer_device)

    def _sample_env_motion_start_time(self, assigned_ids: Sequence[int] | torch.Tensor) -> None:
        """为指定 assigned env 采样 motion 起始时间。

        Sample the start time for the assigned envs. (at reset)
        This samples the start time for the assigned envs, which is independent from the motion selection.
        """
        assert assigned_ids is not None  # type: ignore

        if self.cfg.motion_start_from_middle_range[1] > 0.0:
            # 起始比例范围必须合法。
            assert (
                self.cfg.motion_start_from_middle_range[0] >= 0
                and self.cfg.motion_start_from_middle_range[1] >= self.cfg.motion_start_from_middle_range[0]
            ), (
                "motion_start_from_middle_range should be non-negative and the second value should be larger than the"
                " first one."
            )
            # 在比例范围内采样起始比例。
            random_start_time = (
                torch.rand(
                    len(assigned_ids),
                    device=self.buffer_device,
                )
                * (self.cfg.motion_start_from_middle_range[1] - self.cfg.motion_start_from_middle_range[0])
                + self.cfg.motion_start_from_middle_range[0]
            )
            # 比例乘以 motion 总帧数，再除以帧率，得到秒。
            random_start_time *= self._all_motion_sequences.buffer_length[
                self._assigned_env_motion_selection[assigned_ids]
            ].to(torch.float)
            random_start_time /= self._all_motion_sequences.framerate[
                self._assigned_env_motion_selection[assigned_ids]
            ].to(torch.float)
            # 写入每个 assigned env 的起始时间。
            self._motion_buffer_start_time_s[assigned_ids] = random_start_time

        if hasattr(self, "_motion_bin_weights"):
            # 若启用了 motion bin 权重，则起始时间由 bin 采样覆盖。
            motion_ids = self._assigned_env_motion_selection[assigned_ids]
            self._motion_buffer_start_time_s[assigned_ids] = sample_start_times(
                motion_ids, self._motion_bin_weights, self.buffer_device, self.cfg.motion_bin_length_s
            )

    def _sample_as_concat_motion_bins(self, assigned_ids: Sequence[int] | torch.Tensor) -> None:
        """把所有 motion bin 拼成一个全局分布后采样 motion id 和起始时间。"""
        # 直接在所有 bin 的拼接权重上采样扁平 bin id。
        flattened_bin_ids = torch.multinomial(
            self._motion_bin_weights._concatenated_tensor,
            len(assigned_ids),
            replacement=True,
        ).to(self.buffer_device)
        # 将扁平 bin id 还原为 (motion_id, motion 内部 bin_id)。
        motion_ids, bin_ids = self._motion_bin_weights.unwarp_flattened_idx(flattened_bin_ids)
        # 写入 motion 选择。
        self._assigned_env_motion_selection[assigned_ids] = motion_ids
        # 起始时间 = bin 起点 + bin 内随机偏移。
        self._motion_buffer_start_time_s[assigned_ids] = (
            bin_ids * self.cfg.motion_bin_length_s
            + torch.rand(len(assigned_ids), device=self.buffer_device) * self.cfg.motion_bin_length_s
        )

    """
    Internal helper functions (Others).
    """

    def _get_motion_based_origin(self, env_origins: torch.Tensor, env_ids: Sequence[int] | torch.Tensor):
        """返回 motion 应该使用的环境 origin。

        普通 AMASS motion 直接使用 scene.env_origins；TerrainMotion 会覆盖该函数。
        """
        return env_origins[env_ids]
