"""Motion reference 使用的数据容器。

本文件只定义 dataclass，不负责加载文件或更新时序。可以把它理解为三类 buffer：
- ``MotionSequence``：完整动作片段，通常由 motion file loader 读入内存。
- ``MotionReferenceData``：manager 每个 env step 提供给 command/reward 的未来参考帧。
- ``MotionReferenceState``：reset 机器人时需要的一帧初始状态。

坐标系命名约定：
- ``*_w``：world/world frame，世界坐标系。
- ``*_b``：base frame，机器人 base 局部坐标系。
- ``quat``：四元数顺序为 ``(w, x, y, z)``。
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import dataclass

import instinctlab.utils.torch as torch_utils


@dataclass
class MotionSequence:
    """离线动作序列的标准内存格式。

    这个结构通常由 AMASS/AIST++ 等 loader 构造。除了 root 和 joint 数据外，
    还会预计算关注 link 的位姿/速度，避免仿真中每步重复做昂贵计算。

    每个字段可以带 batch 维 ``[N, ...]``，也可以是不带 batch 的单条 motion。
    """

    joint_pos: torch.Tensor = None  # type: ignore
    """机器人模型的关节位置。

    Shape: [N, num_frames, num_joints], N is the batch size.
    """

    joint_vel: torch.Tensor = None  # type: ignore
    """机器人模型的关节速度。

    Shape: [N, num_frames, num_joints], N is the batch size.
    """

    base_pos_w: torch.Tensor = None  # type: ignore
    """机器人 base/root 的世界系位置。

    Shape: [N, num_frames, 3], N is the batch size.
    """

    base_lin_vel_w: torch.Tensor = None  # type: ignore
    """机器人 base/root 的世界系线速度。

    Shape: [N, num_frames, 3], N is the batch size.
    """

    base_quat_w: torch.Tensor = None  # type: ignore
    """机器人 base/root 的世界系四元数，顺序为 (w, x, y, z)。

    Shape: [N, num_frames, 4], N is the batch size.
    """

    base_ang_vel_w: torch.Tensor = None  # type: ignore
    """机器人 base/root 的世界系角速度。

    Shape: [N, num_frames, 3], N is the batch size.
    """

    framerate: torch.Tensor = None  # type: ignore
    """动作数据原始帧率。

    Shape: [N,], N is the batch size.
    """

    buffer_length: torch.Tensor = None  # type: ignore
    """每条 motion 的帧数。

    Shape: [N,], N is the batch size.
    """

    link_pos_b: torch.Tensor = None  # type: ignore
    """关注 link 在参考 base 坐标系下的位置。

    NOTE: This is a passive parameter computed from joint_poss.

    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_quat_b: torch.Tensor = None  # type: ignore
    """关注 link 在参考 base 坐标系下的四元数。

    NOTE: This is a passive parameter computed from joint_poss.

    Shape: [N, num_frames, num_links, 4], N is the batch size.
    """

    link_pos_w: torch.Tensor = None  # type: ignore
    """关注 link 在世界坐标系下的位置。

    NOTE: This is a passive parameter computed from base_pos, base_quat, and joint_poss.

    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_quat_w: torch.Tensor = None  # type: ignore
    """关注 link 在世界坐标系下的四元数。

    Shape: [N, num_frames, num_links, 4], in (w, x, y, z), N is the batch size.
    """

    link_lin_vel_b: torch.Tensor = None  # type: ignore
    """关注 link 在参考 base 坐标系下的线速度。

    NOTE: This is a passive parameter computed from joint_vels.
    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_ang_vel_b: torch.Tensor = None  # type: ignore
    """关注 link 在参考 base 坐标系下的角速度。

    NOTE: This is a passive parameter computed from joint_vels.
    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_lin_vel_w: torch.Tensor = None  # type: ignore
    """关注 link 在世界坐标系下的线速度。

    NOTE: This is a passive parameter computed from base_lin_vel, base_quat, and joint_vels.
    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_ang_vel_w: torch.Tensor = None  # type: ignore
    """关注 link 在世界坐标系下的角速度。

    NOTE: This is a passive parameter computed from base_ang_vel, base_quat, and joint_vels.
    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    attrs_with_frame_dim: tuple = (
        "joint_pos",
        "joint_vel",
        "base_pos_w",
        "base_lin_vel_w",
        "base_quat_w",
        "base_ang_vel_w",
        "link_pos_b",
        "link_quat_b",
        "link_pos_w",
        "link_quat_w",
        "link_lin_vel_b",
        "link_ang_vel_b",
        "link_lin_vel_w",
        "link_ang_vel_w",
    )
    # 这些字段都含有 frame 维度，通常形状第 0 维是 batch，第 1 维是 num_frames。
    attrs_only_batch_dim: tuple = ("framerate", "buffer_length")
    # 这些字段只有 batch 维，没有逐帧维度。

    @staticmethod
    def make_empty(
        batch_size: int,
        num_frames: int,
        num_joints: int,
        num_links: int,
        device=torch.device("cpu"),
    ) -> MotionSequence:
        """创建一个全零的固定形状 MotionSequence。

        适用于已经知道 batch_size、num_frames、num_joints、num_links 的场景。
        """
        # 分配所有字段；位置/速度初始化为 0。
        return_ = MotionSequence(
            joint_pos=torch.zeros(batch_size, num_frames, num_joints, device=device),
            joint_vel=torch.zeros(batch_size, num_frames, num_joints, device=device),
            base_pos_w=torch.zeros(batch_size, num_frames, 3, device=device),
            base_lin_vel_w=torch.zeros(batch_size, num_frames, 3, device=device),
            base_quat_w=torch.zeros(batch_size, num_frames, 4, device=device),
            base_ang_vel_w=torch.zeros(batch_size, num_frames, 3, device=device),
            framerate=torch.zeros(batch_size, dtype=torch.int, device=device),
            buffer_length=torch.zeros(batch_size, dtype=torch.int, device=device),
            link_pos_b=torch.zeros(batch_size, num_frames, num_links, 3, device=device),
            link_quat_b=torch.zeros(batch_size, num_frames, num_links, 4, device=device),
            link_pos_w=torch.zeros(batch_size, num_frames, num_links, 3, device=device),
            link_quat_w=torch.zeros(batch_size, num_frames, num_links, 4, device=device),
            link_lin_vel_b=torch.zeros(batch_size, num_frames, num_links, 3, device=device),
            link_ang_vel_b=torch.zeros(batch_size, num_frames, num_links, 3, device=device),
            link_lin_vel_w=torch.zeros(batch_size, num_frames, num_links, 3, device=device),
            link_ang_vel_w=torch.zeros(batch_size, num_frames, num_links, 3, device=device),
        )
        # 四元数不能全零；初始化为单位四元数 (1, 0, 0, 0)。
        return_.base_quat_w[:, :, 0] = 1.0  # Set the w component of the quaternion to 1.0
        return_.link_quat_b[:, :, :, 0] = 1.0  # Set the w component of the link quaternions to 1.0
        return_.link_quat_w[:, :, :, 0] = 1.0  # Set the w component of the link quaternions to 1.0
        return return_

    @staticmethod
    def make_emtpy_concat_batch(
        buffer_lengths: Sequence[int],
        num_joints: int,
        num_links: int,
        device=torch.device("cpu"),
    ) -> MotionSequence:
        """创建使用 ConcatBatchTensor 存储的变长 MotionSequence。

        不同 motion 的帧数可以不同，因此用 ``buffer_lengths`` 描述每条 motion
        的长度，并把所有帧拼接到一块连续张量里。
        """
        # 每个字段使用 ConcatBatchTensor，逻辑上仍然是 batch，但底层是拼接存储。
        return_ = MotionSequence(
            joint_pos=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_joints,), device=device
            ),  # type: ignore
            joint_vel=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_joints,), device=device
            ),  # type: ignore
            base_pos_w=torch_utils.ConcatBatchTensor(batch_sizes=buffer_lengths, data_shape=(3,), device=device),  # type: ignore
            base_lin_vel_w=torch_utils.ConcatBatchTensor(batch_sizes=buffer_lengths, data_shape=(3,), device=device),  # type: ignore
            base_quat_w=torch_utils.ConcatBatchTensor(batch_sizes=buffer_lengths, data_shape=(4,), device=device),  # type: ignore
            base_ang_vel_w=torch_utils.ConcatBatchTensor(batch_sizes=buffer_lengths, data_shape=(3,), device=device),  # type: ignore
            framerate=torch.zeros((len(buffer_lengths),), device=device),
            buffer_length=torch.tensor(buffer_lengths, device=device),
            link_pos_b=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_links, 3), device=device
            ),  # type: ignore
            link_quat_b=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_links, 4), device=device
            ),  # type: ignore
            link_pos_w=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_links, 3), device=device
            ),  # type: ignore
            link_quat_w=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_links, 4), device=device
            ),  # type: ignore
            link_lin_vel_b=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_links, 3), device=device
            ),  # type: ignore
            link_ang_vel_b=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_links, 3), device=device
            ),  # type: ignore
            link_lin_vel_w=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_links, 3), device=device
            ),  # type: ignore
            link_ang_vel_w=torch_utils.ConcatBatchTensor(
                batch_sizes=buffer_lengths, data_shape=(num_links, 3), device=device
            ),  # type: ignore
        )
        # 将所有四元数初始化为单位四元数。
        return_.base_quat_w.fill_data(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device))  # type: ignore
        return_.link_quat_b.fill_data(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).unsqueeze(0).expand(num_links, -1))  # type: ignore
        return_.link_quat_w.fill_data(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).unsqueeze(0).expand(num_links, -1))  # type: ignore
        return return_

    def __post_init__(self):
        if not self.joint_pos is None:
            # 如果 joint_pos 不为空，说明这是一个已初始化的 MotionSequence。
            # 所有带 frame 维的字段都必须有相同 batch 维，避免后续按 env/motion 索引错位。
            assert all(
                getattr(self, attr).shape[0] == self.joint_pos.shape[0] for attr in self.attrs_with_frame_dim
            ), "All attributes should have the same leading dimension."
        else:
            # 如果 joint_pos 为空，则要求所有字段都为空，避免半初始化状态。
            assert all(
                getattr(self, attr) is None for attr in (self.attrs_with_frame_dim + self.attrs_only_batch_dim)
            ), "All attributes should be None or not None."


@dataclass
class MotionReferenceData:
    """仿真运行时提供给 command/reward 的参考数据。

    与 MotionSequence 不同，这里通常只保存当前时刻起未来 ``num_frames`` 帧的
    参考，batch 维对应 IsaacLab 中的并行环境数。
    """

    joint_pos: torch.Tensor = None  # type: ignore
    """目标关节位置，使用机器人 URDF 坐标定义。

    Shape: [N, num_frames, num_joints], N is the batch size.
    """

    joint_vel: torch.Tensor = None  # type: ignore
    """目标关节速度。

    Shape: [N, num_frames, num_joints], N is the batch size.
    """

    joint_pos_mask: torch.Tensor = None  # type: ignore
    """关节位置有效性 mask；False 表示该关节位置不应被 command/reward 使用。

    Shape: [N, num_frames, num_joints], N is the batch size.
    """

    joint_vel_mask: torch.Tensor = None  # type: ignore
    """关节速度有效性 mask；False 表示该关节速度参考无效。

    Shape: [N, num_frames, num_joints], N is the batch size.
    """

    base_pos_w: torch.Tensor = None  # type: ignore
    """目标 base 世界系位置。

    Shape: [N, num_frames, 3], N is the batch size.
    """

    base_lin_vel_w: torch.Tensor = None  # type: ignore
    """目标 base 世界系线速度。

    Shape: [N, num_frames, 3], N is the batch size.
    """

    base_quat_w: torch.Tensor = None  # type: ignore
    """目标 base 世界系四元数，顺序为 (w, x, y, z)。

    Shape: [N, num_frames, 4], in (w, x, y, z), N is the batch size.
    """

    base_ang_vel_w: torch.Tensor = None  # type: ignore
    """目标 base 世界系角速度。

    Shape: [N, num_frames, 3], N is the batch size.
    """

    base_pos_plane_mask: torch.Tensor = None  # type: ignore
    """base 平面位置 xy 是否有效的 mask。

    Shape: [N, num_frames], N is the batch size for each term.
    """
    base_pos_height_mask: torch.Tensor = None  # type: ignore
    """base 高度 z 是否有效的 mask。

    Shape: [N, num_frames], N is the batch size for each term.
    """
    base_orientation_mask: torch.Tensor = None  # type: ignore
    """base 完整姿态 orientation 是否有效的 mask。

    Shape: [N, num_frames], N is the batch size for each term.
    """
    base_heading_mask: torch.Tensor = None  # type: ignore
    """base heading/yaw 是否有效的 mask。

    Shape: [N, num_frames], N is the batch size for each term.
    """

    link_pos_b: torch.Tensor = None  # type: ignore
    """关注 link 在 base 坐标系下的位置。

    这里的 base 通常是 motion reference 刷新时的参考 base，用于 command 中的局部 link 跟踪。

    NOTE: This is a passive parameter computed from base_pos, base_quat, and joint_poss.

    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_quat_b: torch.Tensor = None  # type: ignore
    """关注 link 在 base 坐标系下的四元数。

    NOTE: This is a passive parameter computed from base_pos, base_quat, and joint_poss.

    Shape: [N, num_frames, num_links, 4], in (w, x, y, z), N is the batch size.
    """

    link_pos_w: torch.Tensor = None  # type: ignore
    """关注 link 在世界坐标系下的位置。

    NOTE: This is a passive parameter computed from base_pos, base_quat, and joint_poss.

    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_quat_w: torch.Tensor = None  # type: ignore
    """关注 link 在世界坐标系下的四元数。

    Shape: [N, num_frames, num_links, 4], in (w, x, y, z), N is the batch size.
    """

    link_lin_vel_b: torch.Tensor = None  # type: ignore
    """关注 link 在 base 坐标系下的线速度。

    NOTE: This is a passive parameter computed from base_lin_vel, base_quat, and joint_vels.
    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_ang_vel_b: torch.Tensor = None  # type: ignore
    """关注 link 在 base 坐标系下的角速度。

    NOTE: This is a passive parameter computed from base_ang_vel, base_quat, and joint_vels.
    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_lin_vel_w: torch.Tensor = None  # type: ignore
    """关注 link 在世界坐标系下的线速度。

    NOTE: This is a passive parameter computed from base_lin_vel, base_quat, and joint_vels.
    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_ang_vel_w: torch.Tensor = None  # type: ignore
    """关注 link 在世界坐标系下的角速度。

    NOTE: This is a passive parameter computed from base_ang_vel, base_quat, and joint_vels.
    Shape: [N, num_frames, num_links, 3], N is the batch size.
    """

    link_pos_mask: torch.Tensor = None  # type: ignore
    """link 位置有效性 mask。

    Shape: [N, num_frames, num_links], N is the batch size.
    """

    link_rot_mask: torch.Tensor = None  # type: ignore
    """link 旋转有效性 mask。

    Shape: [N, num_frames, num_links], N is the batch size.
    """

    time_to_target_frame: torch.Tensor = None  # type: ignore
    """从当前刷新时刻到各参考帧的目标时间，单位秒。

    Shape: [N, num_frames], N is the batch size.
    """

    validity: torch.Tensor = None  # type: ignore
    """每个环境每个参考帧是否有效。

    A boolean tensor indicating whether the current data is valid or not.
    Usually indicating the data buffer is exhausted or not.

    Shape: [N, num_frames], N is the batch size.
    """

    @staticmethod
    def make_empty(
        num_envs: int,
        num_frames: int,
        num_joints: int,
        num_links: int,
        device=torch.device("cpu"),
    ) -> MotionReferenceData:
        """创建运行时参考数据空 buffer。

        validity 初始为 False，表示数据尚未由 MotionBuffer 填充；mask 默认 True，
        表示字段本身默认可用，具体无效性由 loader/manager 覆盖。
        """
        # 分配所有运行时参考字段。
        return_ = MotionReferenceData(
            joint_pos=torch.zeros(num_envs, num_frames, num_joints, device=device),
            joint_vel=torch.zeros(num_envs, num_frames, num_joints, device=device),
            joint_pos_mask=torch.ones(num_envs, num_frames, num_joints, device=device, dtype=torch.bool),
            joint_vel_mask=torch.ones(num_envs, num_frames, num_joints, device=device, dtype=torch.bool),
            base_pos_w=torch.zeros(num_envs, num_frames, 3, device=device),
            base_lin_vel_w=torch.zeros(num_envs, num_frames, 3, device=device),
            base_quat_w=torch.zeros(num_envs, num_frames, 4, device=device),
            base_ang_vel_w=torch.zeros(num_envs, num_frames, 3, device=device),
            base_pos_plane_mask=torch.ones(num_envs, num_frames, device=device, dtype=torch.bool),
            base_pos_height_mask=torch.ones(num_envs, num_frames, device=device, dtype=torch.bool),
            base_orientation_mask=torch.ones(num_envs, num_frames, device=device, dtype=torch.bool),
            base_heading_mask=torch.ones(num_envs, num_frames, device=device, dtype=torch.bool),
            link_pos_b=torch.zeros(num_envs, num_frames, num_links, 3, device=device),
            link_quat_b=torch.zeros(num_envs, num_frames, num_links, 4, device=device),
            link_pos_w=torch.zeros(num_envs, num_frames, num_links, 3, device=device),
            link_quat_w=torch.zeros(num_envs, num_frames, num_links, 4, device=device),
            link_lin_vel_b=torch.zeros(num_envs, num_frames, num_links, 3, device=device),
            link_ang_vel_b=torch.zeros(num_envs, num_frames, num_links, 3, device=device),
            link_lin_vel_w=torch.zeros(num_envs, num_frames, num_links, 3, device=device),
            link_ang_vel_w=torch.zeros(num_envs, num_frames, num_links, 3, device=device),
            link_pos_mask=torch.ones(num_envs, num_frames, num_links, device=device, dtype=torch.bool),
            link_rot_mask=torch.ones(num_envs, num_frames, num_links, device=device, dtype=torch.bool),
            time_to_target_frame=torch.zeros(num_envs, num_frames, device=device),
            validity=torch.zeros(num_envs, num_frames, dtype=torch.bool, device=device),
        )
        # 四元数初始化为单位四元数，避免全零四元数导致旋转计算无效。
        return_.base_quat_w[:, :, 0] = 1.0  # Set the w component of the quaternion to 1.0
        return_.link_quat_b[:, :, :, 0] = 1.0  # Set the w component of the link quaternions to 1.0
        return_.link_quat_w[:, :, :, 0] = 1.0  # Set the w component of the link quaternions to 1.0
        return return_


@dataclass
class MotionReferenceState:
    """motion reference 初始帧对应的机器人状态。

    reset 事件会读取该结构，把机器人放到参考运动的起点附近。
    """

    joint_pos: torch.Tensor = None  # type: ignore
    """初始关节位置，形状 (num_envs, num_joints)。"""
    joint_vel: torch.Tensor = None  # type: ignore
    """初始关节速度，形状 (num_envs, num_joints)。"""
    base_pos_w: torch.Tensor = None  # type: ignore
    """初始 base 世界系位置，形状 (num_envs, 3)。"""
    base_quat_w: torch.Tensor = None  # type: ignore
    """初始 base 世界系四元数，形状 (num_envs, 4)。"""
    base_lin_vel_w: torch.Tensor = None  # type: ignore
    """初始 base 世界系线速度，形状 (num_envs, 3)。"""
    base_ang_vel_w: torch.Tensor = None  # type: ignore
    """初始 base 世界系角速度，形状 (num_envs, 3)。"""

    # link 状态可以从 root + joint 通过 FK 得到，因此 reset 状态中不单独保存 link 位姿。

    def __post_init__(self):
        if not self.joint_pos is None:
            # 已初始化状态要求 joint_pos 和 joint_vel 形状一致。
            assert (
                self.joint_pos.shape == self.joint_vel.shape
            ), "The shape of joint_pos and joint_vel should be the same."
            # 所有字段的 batch/env 维必须一致。
            assert (
                self.joint_pos.shape[0] == self.base_pos_w.shape[0] == self.base_quat_w.shape[0]
            ), "The first dimension of joint_pos, base_pos, base_quat, and base_lin_vel should be the same."
        else:
            # 若 joint_pos 为空，则认为整个结构为空，所有字段都必须是 None。
            assert (
                self.joint_pos is None
                and self.joint_vel is None
                and self.base_pos_w is None
                and self.base_quat_w is None
                and self.base_lin_vel_w is None
                and self.base_ang_vel_w is None
            ), "All attributes should be None or not None."

    @staticmethod
    def make_empty(
        num_envs: int,
        num_joints: int,
        device=torch.device("cpu"),
    ) -> MotionReferenceState:
        """创建 reset 状态空 buffer。"""
        # 位置/速度初始化为 0。
        return_ = MotionReferenceState(
            joint_pos=torch.zeros(num_envs, num_joints, device=device),
            joint_vel=torch.zeros(num_envs, num_joints, device=device),
            base_pos_w=torch.zeros(num_envs, 3, device=device),
            base_quat_w=torch.zeros(num_envs, 4, device=device),
            base_lin_vel_w=torch.zeros(num_envs, 3, device=device),
            base_ang_vel_w=torch.zeros(num_envs, 3, device=device),
        )
        # base 四元数初始化为单位四元数。
        return_.base_quat_w[:, 0] = 1.0
        return return_

    def __getitem__(self, idx: Sequence[int] | torch.Tensor | None):
        """按 env 索引切片，返回新的 MotionReferenceState 视图。"""
        if idx is None:
            # None 表示不切片，直接返回自身。
            return self

        # 对所有字段使用相同索引，保持状态一致。
        return MotionReferenceState(
            joint_pos=self.joint_pos[idx],
            joint_vel=self.joint_vel[idx],
            base_pos_w=self.base_pos_w[idx],
            base_quat_w=self.base_quat_w[idx],
            base_lin_vel_w=self.base_lin_vel_w[idx],
            base_ang_vel_w=self.base_ang_vel_w[idx],
        )
