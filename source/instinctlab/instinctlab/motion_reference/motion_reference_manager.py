from __future__ import annotations

import os
from collections.abc import Sequence
from copy import copy
from prettytable import PrettyTable
from typing import TYPE_CHECKING

import omni.physics.tensors.impl.api as physx

import isaaclab.utils.math as math_utils
import isaaclab.utils.string as string_utils
from isaaclab.markers import VisualizationMarkers
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import SensorBase
from isaaclab.utils.buffers import TimestampedBuffer

from instinctlab.utils.prims import get_articulation_view

from .motion_reference_data import MotionReferenceData, MotionReferenceState

if TYPE_CHECKING:
    from .motion_reference_cfg import MotionReferenceManagerCfg
    from .motion_buffer import MotionBuffer

import numpy as np
import torch
import torch.distributed as dist

import pytorch_kinematics as pk


class MotionReferenceManager(SensorBase):
    """运动参考管理器。

    它继承 IsaacLab 的 ``SensorBase``，因此会像传感器一样按 update_period 更新。
    主要职责是：管理多个 MotionBuffer、按环境采样动作、维护未来参考帧、
    提供 reset 初始状态、支持对称增强和调试可视化。

    The manager to handle all motion references. There are multiple types of motion references
    should be supported:
        1. PlaneDataset: as from pre-collected dataset. The robot's base pose trajectory is in the
            world frame.
        2. InteractiveDataset: as from the pre-collected dataset. The robot's base pose trajectory is in
            the world frame. Also, the dataset is labeled with objects to interact with and can tell
            us how to generate the interaction objects at simulation initialization.
        3. TerrainDataset: as from the pre-collected dataset. The robot's base pose trajectory is in
            the world frame. Also, the dataset is labeled with terrain information and can tell us
            how to generate the terrain at simulation initialization.
        4. GenerativeMotion: for example locomotion command can be directly generated from the robot's
            current state. But this type of motion reference only contains the robot's base pose
            trajectory. And this type of motion reference does not need motion_reference_buffer.
    """

    cfg: MotionReferenceManagerCfg

    def __init__(
        self,
        cfg: MotionReferenceManagerCfg,
    ):
        """初始化 motion reference manager。"""
        # SensorBase 会保存 cfg、设备、timestamp 等 sensor 通用状态。
        super().__init__(cfg)
        # 显式标注 cfg 类型，方便 IDE 和类型检查理解配置字段。
        self.cfg: MotionReferenceManagerCfg

    def __str__(self):
        """返回当前启用 motion buffer 的表格摘要。"""
        # 打印 manager 中有多少个可用 buffer。
        msg = f"<MotionReferenceManager> contains {len(self._motion_buffers)} motion buffers to use.\n"

        # 创建 pretty table，用于显示每个 buffer 的轨迹数量。
        table = PrettyTable()
        table.title = f"Active Motion Buffers"
        table.field_names = ["Name", "Num Trajectories"]
        # set alignment of table columns
        table.align["Name"] = "l"
        table.align["Num Trajectories"] = "r"
        # 逐个 buffer 添加名称和轨迹数。
        for name, buffer in self._motion_buffers.items():
            table.add_row([name, buffer.num_trajectories])
        # convert table to string
        msg += table.get_string()
        msg += "\n"

        return msg

    """
    Properties
    """

    @property
    def data(self) -> MotionReferenceData:
        """返回未来参考帧数据；若 sensor 过期则先触发更新。"""
        # SensorBase 内部会根据 update_period 判断哪些 env 需要更新。
        self._update_outdated_buffers()
        # 返回缓存好的 MotionReferenceData。
        return self._data

    @property
    def reference_frame(self) -> MotionReferenceData:
        """当前时刻的一帧参考状态。

        与 ``data`` 中未来多帧不同，reference_frame 只采样当前 timestamp 的一帧，
        常用于 imitation reward 或 reset 后的逐步跟随。
        """
        # 判断哪些环境的 reference_frame 缓存已经过期。
        outdated_mask = torch.logical_or(
            (self._reference_frame_timestamp - self._timestamp).abs() > 1e-6, self._reference_frame_timestamp < 1e-6
        )
        if outdated_mask.any():
            # 只更新过期环境，避免每次 property 访问都重新采样。
            env_ids_to_update = self._ALL_INDICES[outdated_mask]
            for name, buffer in self._motion_buffers.items():
                # 每个 buffer 只负责自己分配到的连续 env slice。
                env_ids_assignment = self._motion_buffer_assignment[name]
                assert env_ids_assignment.step is None, "Only support continuous env_ids assignment for now."
                # 从全局待更新 env 中筛出属于当前 buffer 的 env。
                env_ids_this_buffer_mask = torch.logical_and(
                    env_ids_to_update >= env_ids_assignment.start, env_ids_to_update < env_ids_assignment.stop
                )
                env_ids_this_buffer = env_ids_to_update[env_ids_this_buffer_mask]
                # 用当前 timestamp 采样一帧参考数据，写入 _reference_frame。
                buffer.fill_motion_data(
                    env_ids_this_buffer,
                    self._timestamp[env_ids_this_buffer].unsqueeze(-1),  # (N, 1)
                    self.env_origins,
                    self._reference_frame,
                )
                # 如果该环境被采样为对称增强，则把 reference_frame 原地镜像。
                if self._symmetric_augmentation_conditions_met:
                    env_ids_to_augment = env_ids_this_buffer[self._env_symmetric_augmentation_mask[env_ids_this_buffer]]
                    self._symmetric_augment_reference_data(self._reference_frame, env_ids_to_augment)
            # 更新 timestamp，表示这些环境的 reference_frame 已同步到当前时间。
            self._reference_frame_timestamp[outdated_mask] = self._timestamp[outdated_mask]
        return self._reference_frame

    @property
    def reference_relative_base_pos(self) -> torch.Tensor:
        """参考 base 的“相对世界系”位置。

        为了比较世界系 link 位置，同时消除机器人和参考整体 x/y 平移差异，
        这里使用真实机器人当前 x/y，但保留参考 z 高度。

        To compute the reference link pos/orientation in the world frame (but relative to current robot's position)
        we compute a reference base position matching robot's x-y position but no z position.
        Shape: (num_envs, 3)
        """
        if ((self._reference_relative_base_pos.timestamp - self._timestamp).abs() > 1e-6).any():
            # 从仿真 view 读取当前机器人 root transform 的位置部分。
            self._reference_relative_base_pos.data = self._view.get_root_transforms().clone()[:, :3]
            # z 高度仍然使用参考帧高度，避免把参考整体贴到机器人当前高度。
            self._reference_relative_base_pos.data[:, 2] = self.reference_frame.base_pos_w[:, 0, 2]
            self._reference_relative_base_pos.timestamp = self._timestamp.clone()
        return self._reference_relative_base_pos.data

    @property
    def reference_relative_delta_quat(self) -> torch.Tensor:
        """参考到机器人 yaw 的相对旋转修正量。

        它只保留 yaw 修正：让参考 link 在世界系中朝向机器人当前 heading，
        但不改变参考自身 roll/pitch。

        To rotate the link's pos_w/quat_w and match the robot's rotation, in order to compare with
        the robot's actual link pos_w/quat_w, we need to correct its yaw.
        Any world-frame rotation in the motion reference left-multiply by this quat will get the robot's relative frame position.
        Shape: (num_envs, 4)
        """
        if ((self._reference_relative_delta_quat.timestamp - self._timestamp).abs() > 1e-6).any():
            # PhysX root transform 四元数是 xyzw，这里转换成项目统一的 wxyz。
            _view_quat = math_utils.convert_quat(self._view.get_root_transforms().clone()[:, 3:7], to="wxyz")
            # 当前机器人姿态 * 参考姿态逆 = 从参考到机器人的相对旋转；再只取 yaw。
            self._reference_relative_delta_quat.data = math_utils.yaw_quat(
                math_utils.quat_mul(
                    _view_quat,
                    math_utils.quat_inv(self.reference_frame.base_quat_w[:, 0]),
                )
            )
            self._reference_relative_delta_quat.timestamp = self._timestamp.clone()
        return self._reference_relative_delta_quat.data

    @property
    def reference_link_pos_relative_w(self) -> torch.Tensor:
        """相对世界系下的参考 link 位置。

        假设参考 base 平移到机器人当前 x/y，heading 也对齐机器人，然后计算
        参考 link 的世界坐标位置。

        Assuming the motion's base frame is at the robot's x-y position, heading;
        joint_pos / roll-pitch remains the same, the links' position in the world frame.
        Shape: (num_envs, num_links, 3)
        """
        if ((self._reference_link_pos_relative_w.timestamp - self._timestamp).abs() > 1e-6).any():
            # 将 yaw 修正扩展到每个 link。
            delta_quat = self.reference_relative_delta_quat.unsqueeze(1).expand(
                -1,
                self.num_link_of_interests,
                -1,
            )
            # 将相对 base 位置扩展到每个 link。
            base_pos = self.reference_relative_base_pos.unsqueeze(1).expand(
                -1,
                self.num_link_of_interests,
                -1,
            )
            # link 相对参考 base 的世界系偏移经过 yaw 修正后，加到新的相对 base 位置上。
            self._reference_link_pos_relative_w.data = base_pos + math_utils.quat_apply(
                delta_quat,
                self.reference_frame.link_pos_w[:, 0]
                - self.reference_frame.base_pos_w.expand(
                    -1,
                    self.num_link_of_interests,
                    -1,
                ),
            )
            self._reference_link_pos_relative_w.timestamp = self._timestamp.clone()
        return self._reference_link_pos_relative_w.data

    @property
    def reference_link_quat_relative_w(self) -> torch.Tensor:
        """相对世界系下的参考 link 姿态。

        用 reference_relative_delta_quat 左乘原始参考 link 世界姿态，使参考 heading
        对齐当前机器人 heading。

        Assuming the motion's base frame is at the robot's x-y position, heading;
        joint_pos / roll-pitch remains the same, the links' quaternion in the world frame.
        (w, x, y, z) format.
        Shape: (num_envs, num_links, 4)
        """
        if ((self._reference_link_quat_relative_w.timestamp - self._timestamp).abs() > 1e-6).any():
            # 对每个 link 应用同一个 yaw 修正四元数。
            self._reference_link_quat_relative_w.data = math_utils.quat_mul(
                self.reference_relative_delta_quat.unsqueeze(1).expand(
                    -1,
                    self.num_link_of_interests,
                    -1,
                ),
                self.reference_frame.link_quat_w[:, 0],
            )
            self._reference_link_quat_relative_w.timestamp = self._timestamp.clone()
        return self._reference_link_quat_relative_w.data

    @property
    def num_frames(self) -> int:
        """每次提供的未来参考帧数量。"""
        return self.cfg.num_frames

    @property
    def num_link_of_interests(self) -> int:
        """配置中关注 link 的数量。"""
        return len(self.cfg.link_of_interests)

    @property
    def num_joints(self):
        """机器人 DOF 数量。"""
        return self._view.max_dofs

    @property
    def joint_names(self) -> list[str]:
        """Get the joint names of the articulation."""
        return self.isaac_joint_names

    @property
    def num_bodies(self):
        """关注 body/link 数量；用于兼容 SceneEntity 风格接口。"""
        return len(self.cfg.link_of_interests)

    @property
    def body_names(self) -> list[str]:
        """Get the link names of the articulation."""
        return self.cfg.link_of_interests

    @property
    def num_link_to_ref(self) -> int:
        """真正会在参考数据中计算的 link 数量。"""
        if self.cfg.robot_model_path is None or self.cfg.link_of_interests is None:
            return 0
        else:
            return len(self.cfg.link_of_interests)

    @property
    def frame_interval_s(self) -> torch.Tensor:
        """Shape: (num_envs,)"""
        return self._frame_interval_s

    @property
    def ALL_INDICES(self) -> torch.Tensor:
        """所有环境的批量索引张量，形状 (num_envs,)。"""
        return self._ALL_INDICES

    @property
    def time_passed_from_update(self) -> torch.Tensor:
        """距离上次 reference data 刷新的时间，形状 (num_envs,)。"""
        return self._timestamp - self._timestamp_last_update

    @property
    def is_at_keyframe(self) -> torch.Tensor:
        """Whether the passed time is at the multiple of frame_interval_s
        NOTE: currently assuming all frame interval are the same across frames in a given env.
        """
        return torch.where(
            self._timestamp > self._timestamp_last_update,
            (torch.clip(self.time_passed_from_update, min=0.0) % self.frame_interval_s) < 1e-6,
            torch.zeros_like(self._timestamp, dtype=torch.bool),
        )

    @property
    def aiming_frame_idx(self) -> torch.Tensor:
        """当前每个环境应该跟踪的参考帧索引。

        例：第 0 帧通常对应 ``timestamp_last_update + frame_interval_s``。
        当经过时间刚好等于 frame_interval_s 时，仍然认为目标帧是 0。
        如果所有参考帧都已经过期，则索引被置为 -1。
        """
        if ((self._aiming_frame_idx.timestamp - self._timestamp).abs() > 1e-6).any():
            # 经过时间和每帧目标时间比较，统计已经越过多少个目标帧。
            time_passed_from_update = self.time_passed_from_update  # (N,)
            time_to_target_frame = self.data.time_to_target_frame  # (N, num_frames)
            aiming_frame_idx = torch.sum(
                torch.logical_and(
                    time_passed_from_update.unsqueeze(-1) > time_to_target_frame,
                    time_to_target_frame > 0.0,
                ),
                dim=-1,
            )  # (N,)
            # 若越过了所有帧，说明没有有效 aiming frame。
            aiming_frame_idx[aiming_frame_idx >= self.num_frames] = -1
            self._aiming_frame_idx.data = aiming_frame_idx
            self._aiming_frame_idx.timestamp = self._timestamp.clone()
        return self._aiming_frame_idx.data

    @property
    def time_to_aiming_frame(self) -> torch.Tensor:
        """距离当前 aiming frame 的剩余时间，形状 (num_envs,)。"""
        return (self.aiming_frame_idx + 1) * self.frame_interval_s - (self.time_passed_from_update)

    @property
    def env_origins(self) -> torch.Tensor:
        """每个环境的世界原点偏移；若 scene 尚未匹配，则默认为 0。"""
        return (
            self._env_origins if hasattr(self, "_env_origins") else torch.zeros(self._view.count, 3, device=self.device)
        )

    @property
    def motion_buffers(self) -> dict[str, MotionBuffer]:
        """Get the active motion buffers."""
        return self._motion_buffers

    @property
    def _motion_buffer_num_trajectories(self) -> dict[str, int]:
        """Get the number of trajectories for each motion buffer as (a private, online, class property)."""
        return {name: buffer.num_trajectories for name, buffer in self._motion_buffers.items()}

    @property
    def complete_motion_lengths(self) -> torch.Tensor:
        """The motion reference length for ALL_INDICES in seconds.
        ## NOTE: This property returns the total trajectory length for all envs, EVEN if the env is started from the middle
        of the motion file. The lengths are computed based on the motion buffer's complete_motion_lengths.
        """
        lengths = torch.ones(self._view.count, device=self.device)
        for buffer_name, motion_buffer in self.motion_buffers.items():
            env_ids_assignment = self._motion_buffer_assignment[buffer_name]
            env_ids_this_buffer = self.ALL_INDICES[env_ids_assignment]
            lengths[env_ids_this_buffer] = motion_buffer.complete_motion_lengths

        return lengths

    @property
    def assigned_motion_lengths(self) -> torch.Tensor:
        """The motion reference length for ALL_INDICES in seconds, but only for the assigned env_ids.
        ## NOTE: This property returns the trajectory length for all envs. If the env is started from the middle of a motion
        file, the length is computed as the starting point to the end of the motion file.
        """
        lengths = torch.ones(self._view.count, device=self.device)
        for buffer_name, motion_buffer in self.motion_buffers.items():
            env_ids_assignment = self._motion_buffer_assignment[buffer_name]
            env_ids_this_buffer = self.ALL_INDICES[env_ids_assignment]
            lengths[env_ids_this_buffer] = motion_buffer.assigned_motion_lengths

        return lengths

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        """重置 motion reference manager 及其内部 motion buffer。"""
        assert (
            self.is_initialized
        ), "Motion reference manager is not initialized successfully. Please check the error message above."
        # 调用 SensorBase.reset，重置 sensor 时间戳等通用状态。
        super().reset(env_ids)
        if env_ids is None:
            # None 表示所有环境都 reset。
            env_ids = self.ALL_INDICES

        # 重置各 motion buffer 的采样状态，并重新采样 frame_interval/update_period 等 collate 参数。
        self._reset_motion_buffers(env_ids)
        self._resample_buffer_collate_params(env_ids)
        self._resample_update_period(env_ids)

    def find_joints(
        self, name_keys: str | Sequence[str], joint_subset: list[str] | None = None, preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        """Return the joint_ids of the given joint names. To meet the same interface with the isaaclab SceneEntity.

        Please see the :func:`isaaclab.utils.string.resolve_matching_names` function for more information
        on the name matching.

        Args:
            name_keys: A regular expression or a list of regular expressions to match the joint names.
            joint_subset: A subset of joints to search for. Defaults to None, which means all joints
                in the articulation are searched.
            preserve_order: Whether to preserve the order of the name keys in the output. Defaults to False.

        Returns:
            A tuple of lists containing the joint indices and names.
        """
        if joint_subset is None:
            joint_subset = self.isaac_joint_names
        # find joints
        return string_utils.resolve_matching_names(name_keys, joint_subset, preserve_order)

    def find_bodies(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        """Return the link_ids of the given link names. To meet the same interface with the isaaclab SceneEntity.
        NOTE: This ids are selections across self.cfg.link_of_interests. Not the entire link ids in the articulation.
        """
        # find bodies
        return string_utils.resolve_matching_names(name_keys, self.cfg.link_of_interests, preserve_order)

    def get_init_reference_state(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> MotionReferenceState:
        """获取指定环境 reset 时使用的初始参考状态。"""
        # 转为 device 上的 tensor，便于后续 mask 计算。
        env_ids = torch.as_tensor(env_ids, device=self.device)
        for name, buffer in self._motion_buffers.items():
            # 每个 buffer 只处理自己负责的 env slice。
            env_ids_assignment = self._motion_buffer_assignment[name]
            assert env_ids_assignment.step is None, "Only support continuous env_ids assignment for now."
            # 从请求 env_ids 中筛出属于当前 buffer 的环境。
            env_ids_this_buffer_mask = torch.logical_and(
                env_ids >= env_ids_assignment.start, env_ids < env_ids_assignment.stop
            )
            env_ids_this_buffer = (
                self.ALL_INDICES[env_ids_assignment] if env_ids is None else env_ids[env_ids_this_buffer_mask]
            )
            # 让 buffer 填充 _init_reference_state 中对应 env 的 root/joint 初始状态。
            buffer.fill_init_reference_state(
                env_ids_this_buffer,
                self.env_origins,
                self._init_reference_state,
            )
            # 如果该环境被选中做左右镜像增强，则同步镜像初始状态。
            if self._symmetric_augmentation_conditions_met:
                env_ids_to_augment = env_ids_this_buffer[self._env_symmetric_augmentation_mask[env_ids_this_buffer]]
                # 关节位置/速度按左右映射重排，并对需要反号的关节乘 -1。
                self._init_reference_state.joint_pos[env_ids_to_augment] = self._symmetric_augment_joint_buffer(
                    self._init_reference_state.joint_pos[env_ids_to_augment],
                )
                self._init_reference_state.joint_vel[env_ids_to_augment] = self._symmetric_augment_joint_buffer(
                    self._init_reference_state.joint_vel[env_ids_to_augment],
                )
                # 世界 y 方向取反，对应相对 x-z 平面镜像。
                self._init_reference_state.base_pos_w[env_ids_to_augment, 1] *= -1
                self._init_reference_state.base_quat_w[env_ids_to_augment] = self._symmetric_augment_quat_buffer(
                    self._init_reference_state.base_quat_w[env_ids_to_augment],
                )
                self._init_reference_state.base_lin_vel_w[env_ids_to_augment, 1] *= -1
                self._init_reference_state.base_ang_vel_w[
                    env_ids_to_augment, 1
                ] *= -1  # NOTE: validity provided by chatgpt
        return self._init_reference_state[env_ids]

    def target_link_pose_forward_kinematics(self, joint_pos: torch.Tensor) -> torch.Tensor:
        """根据关节位置计算关注 link 的 base 系位姿。

        Considering the interested link of the motion reference is known from config, the forward kinematics output
        can be fixed to a series of link poses. This function is used to compute the target link poses from the joint
        positions (in isaacSim order).
        NOTE: This method serve as a callable object for the motion buffer to compute the target link poses. It should
        be optimized for faster computation later.
        ## Args:
            - joint_pos: (N, num_dofs) tensor, the joint positions in isaacSim order.
        ## Returns:
            The target link poses in base_link frame. (N, num_link_to_ref, 7) tensor, in the order or `self.cfg.link_of_interests`.
        """
        # 保留输入设备，函数内部可能在 manager device 上计算，最后再转回。
        input_device = joint_pos.device
        # pytorch_kinematics 链在 self.device 上。
        joint_pos = joint_pos.to(self.device)
        # Isaac 和 pytorch_kinematics 的关节顺序可能不同，需要按映射重排。
        all_link_poses = self._robot_kinematics_chain.forward_kinematics(joint_pos[:, self._joint_order_isaac_to_pk])
        # 输出格式为 (N, num_links, 7)，前三维位置，后四维四元数。
        link_pos_quat_b = torch.zeros(joint_pos.shape[0], self.num_link_to_ref, 7, device=self.device)
        for link_idx, link_name in enumerate(self.cfg.link_of_interests):
            # 从 FK 结果中取该 link 的 4x4 齐次变换矩阵。
            pose_mat = all_link_poses[link_name].get_matrix().reshape(-1, 4, 4)
            # 平移部分。
            link_pos_quat_b[:, link_idx, :3] = pose_mat[:, :3, 3]
            # 旋转矩阵转四元数。
            link_pos_quat_b[:, link_idx, 3:] = math_utils.quat_from_matrix(pose_mat[:, :3, :3])
        return link_pos_quat_b.to(input_device)

    def get_current_motion_identifiers(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> list[str]:
        """获取指定环境当前 motion 的唯一标识列表。"""
        if env_ids is None:
            # 默认查询所有环境。
            env_ids = self.ALL_INDICES
        motion_identifiers = []
        for name, buffer in self._motion_buffers.items():
            # 只把属于该 buffer 的 env_ids 传给对应 buffer 查询。
            env_ids_assignment = self._motion_buffer_assignment[name]
            assert env_ids_assignment.step is None, "Only support continuous env_ids assignment for now."
            env_ids_this_buffer_mask = torch.logical_and(
                env_ids >= env_ids_assignment.start, env_ids < env_ids_assignment.stop
            )
            motion_identifiers.extend(buffer.get_current_motion_identifiers(env_ids[env_ids_this_buffer_mask]))  # type: ignore
        return motion_identifiers

    def get_current_motion_weights(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> torch.Tensor:
        """获取指定环境当前 motion 的采样权重。"""
        if env_ids is None:
            env_ids = self.ALL_INDICES
        # 预分配输出，顺序与输入 env_ids 一致。
        motion_weights = torch.empty(len(env_ids), device=self.device, dtype=torch.float32)
        for name, buffer in self._motion_buffers.items():
            # 每个 buffer 填充自己负责环境对应位置的权重。
            env_ids_assignment = self._motion_buffer_assignment[name]
            assert env_ids_assignment.step is None, "Only support continuous env_ids assignment for now."
            env_ids_this_buffer_mask = torch.logical_and(
                env_ids >= env_ids_assignment.start, env_ids < env_ids_assignment.stop
            )
            motion_weights[env_ids_this_buffer_mask] = buffer.get_current_motion_weights(
                env_ids[env_ids_this_buffer_mask]
            )  # type: ignore
        return motion_weights

    def update_motion_weights(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        weight_ratio: float | torch.Tensor = 1.0,
    ):
        """更新指定环境当前 motion 的采样权重。

        常用于课程学习：成功/失败后改变某些 motion 或 bin 的采样概率。

        ## NOTE:
            - multiple motion_buffers is not recommended.
            - multi processing is not recommended.
        """
        if isinstance(weight_ratio, torch.Tensor):
            # 如果每个 env 有不同权重比例，长度必须与 env_ids 对齐。
            assert len(weight_ratio) == len(
                env_ids
            ), "weight_ratio must be a scalar or a tensor with the same length as env_ids."
        for name, buffer in self._motion_buffers.items():
            # 将 env_ids 按 buffer 归属拆分，分别调用子 buffer 的更新函数。
            env_ids_assignment = self._motion_buffer_assignment[name]
            assert env_ids_assignment.step is None, "Only support continuous env_ids assignment for now."
            env_ids_this_buffer_mask = torch.logical_and(
                env_ids >= env_ids_assignment.start, env_ids < env_ids_assignment.stop
            )
            env_ids_this_buffer = env_ids[env_ids_this_buffer_mask]  # type: ignore
            buffer.update_motion_weights(
                env_ids_this_buffer,
                weight_ratio=(
                    weight_ratio[env_ids_this_buffer_mask] if isinstance(weight_ratio, torch.Tensor) else weight_ratio
                ),
            )

    """
    Operations to connect motion_reference with other components in the scene. Must be triggered through events
    ('reset' mode or 'startup' mode).
    """

    def match_scene(self, scene: InteractiveScene):
        """将 motion reference 与当前 scene 匹配。

        某些 motion buffer 需要地形原点、terrain cfg 或交互物体信息，因此必须在
        startup/reset event 中调用该函数。

        Match the motion reference with the scene, including objects and terrain. Considering some of the motion
        reference need to utilize un-flatten terrain, this information must be provided to the motion reference buffer
        and motion reference manager.
        """
        # 保存 scene 管理的 env_origins 对象引用；这里是引用，不是拷贝。
        self._env_origins = scene.env_origins
        for buffer in self.motion_buffers.values():
            # 让每个 buffer 读取它关心的 scene 信息。
            buffer.match_scene(scene)

    """
    Implementation.
    """

    def _initialize_impl(self):
        """SensorBase 初始化钩子：创建 view、buffer、FK 链和内部数据缓存。"""
        # 先执行 SensorBase 的通用初始化。
        super()._initialize_impl()
        # 初始化 MotionReferenceData、reference_frame 等运行时缓存。
        self._initialize_data()
        if self.cfg.robot_model_path is not None:
            # 如果提供 URDF，则构建 pytorch_kinematics 链和 Isaac->PK 关节顺序映射。
            self._initialize_robot_kinematics()
        # 构建配置中所有 motion buffer。
        self._initialize_motion_buffers()
        # 初始化 frame_interval、对称增强 mask、update_period。
        self._resample_buffer_collate_params()
        self._resample_update_period()
        print(self)  # print the tabular information of the motion reference managed buffer.

    def _update_buffers_impl(self, env_ids: Sequence[int] | torch.Tensor):
        """更新指定环境的未来参考帧数据。"""
        # env_ids 是本次 SensorBase 判定需要更新的环境。
        env_ids = torch.as_tensor(env_ids, device=self.device)
        # 计算每个未来帧相对“本次刷新时刻”的目标时间。
        time_to_target_frame = torch.arange(self.cfg.num_frames, device=self.device, dtype=torch.float32)
        if self.cfg.data_start_from == "one_frame_interval":
            # 第 0 帧从下一帧开始，即 t + frame_interval_s。
            time_to_target_frame += 1
        # 复制到每个待更新环境。
        time_to_target_frame = time_to_target_frame.unsqueeze(0).repeat(len(env_ids), 1)
        # 乘以每个环境自己的 frame_interval。
        time_to_target_frame *= self.frame_interval_s[env_ids].unsqueeze(-1)

        for name, buffer in self._motion_buffers.items():
            # 每个 buffer 只填充分配给它的 env。
            env_ids_assignment = self._motion_buffer_assignment[name]
            assert env_ids_assignment.step is None, "Only support continuous env_ids assignment for now."
            env_ids_this_buffer_mask = torch.logical_and(
                env_ids >= env_ids_assignment.start, env_ids < env_ids_assignment.stop
            )
            env_ids_this_buffer = env_ids[env_ids_this_buffer_mask]
            # 采样绝对时间 = 当前 timestamp + 未来帧相对时间。
            buffer.fill_motion_data(
                env_ids_this_buffer,
                self._timestamp[env_ids_this_buffer].unsqueeze(-1) + time_to_target_frame[env_ids_this_buffer_mask],
                self.env_origins,
                self._data,
            )
            # 若环境被选中做对称增强，则对刚填充的数据做镜像。
            if self._symmetric_augmentation_conditions_met:
                env_ids_to_augment = env_ids_this_buffer[self._env_symmetric_augmentation_mask[env_ids_this_buffer]]
                self._symmetric_augment_reference_data(self._data, env_ids_to_augment)
        # 记录每个参考帧距离刷新时刻的目标时间。
        self._data.time_to_target_frame[env_ids] = time_to_target_frame

        # 无效参考帧的 time_to_target_frame 设为 -1，方便 command/reward/termination 屏蔽。
        self._data.time_to_target_frame[self._data.validity == 0] = -1.0

    """
    Manager's internal operations.
    """

    def _initialize_data(self):
        """初始化作为 sensor 输出的内部缓存。"""
        # 创建 PhysX simulation view，用于查找 articulation view。
        self._physics_sim_view = physx.create_simulation_view(self._backend)
        self._physics_sim_view.set_subspace_roots("/")
        # 根据 cfg.prim_path 获取机器人 articulation view。
        self._view: physx.ArticulationView = get_articulation_view(
            self.cfg.prim_path,
            self._physics_sim_view,
        )
        # 所有环境索引，后续大量用于批量高级索引。
        self._ALL_INDICES = torch.arange(self._view.count, device=self.device)
        # Isaac 侧 DOF 名称顺序。
        self.isaac_joint_names = self._view.shared_metatype.dof_names

        # 未来 num_frames 帧参考数据缓存。
        self._data = self.cfg.data_class_type.make_empty(
            self._view.count,
            self.cfg.num_frames,
            self._view.max_dofs,
            self.num_link_to_ref,
            device=self.device,
        )

        # 当前时刻单帧参考缓存，用于 imitation reward。
        self._reference_frame = self.cfg.data_class_type.make_empty(
            self._view.count,
            1,  # num_frames
            self._view.max_dofs,
            self.num_link_to_ref,
            device=self.device,
        )
        # reference_frame 使用懒更新，因此单独维护每个环境的缓存时间戳。
        self._reference_frame_timestamp = torch.zeros(self._view.count, device=self.device)

        # reset 时使用的初始参考状态缓存。
        self._init_reference_state = MotionReferenceState.make_empty(
            self._view.count,
            self._view.max_dofs,
            device=self.device,
        )

        # TimestampedBuffer 用于缓存 aiming_frame_idx，避免同一 step 重复计算。
        self._aiming_frame_idx = TimestampedBuffer()

        # 以下缓存用于“相对世界系”link 参考，供部分 reward 比较使用。
        self._reference_relative_base_pos = TimestampedBuffer()
        self._reference_relative_delta_quat = TimestampedBuffer()
        self._reference_link_pos_relative_w = TimestampedBuffer()
        self._reference_link_quat_relative_w = TimestampedBuffer()

    def _initialize_motion_buffers(self):
        """初始化所有 motion buffer，并处理多进程轨迹切分。

        Initialize all the motion reference buffers by computing specific data range of this process
        (in case of multi-workers).
        """
        # 保存所有启用的 motion buffer 实例。
        self._motion_buffers: dict[str, MotionBuffer] = dict()
        assert len(self.cfg.motion_buffers) > 0, "At least one motion buffer should be specified."
        for motion_buffer_name, motion_buffer_cfg in self.cfg.motion_buffers.items():
            # 从配置中取 class_type，动态实例化具体 buffer。
            motion_buffer_cls: type[MotionBuffer] = motion_buffer_cfg.class_type
            self._motion_buffers[motion_buffer_name] = motion_buffer_cls(
                motion_buffer_cfg,
                articulation_view=self._view,
                link_of_interests=self.cfg.link_of_interests,
                forward_kinematics_func=self.target_link_pose_forward_kinematics,
                device=self.device,
            )
        # 根据 torch.distributed rank/world_size 决定当前进程启用哪些轨迹。
        # referring to how pytorch distributed launch is designed at https://pytorch.org/docs/stable/elastic/run.html
        if dist.is_initialized():
            # 多进程训练：每个 rank 只加载/启用部分 motion。
            local_rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            # 单进程训练：rank=0，world_size=None 表示不切分。
            local_rank = 0
            world_size = None
        # 先切分轨迹，再把 env 分配给仍然启用的 buffer。
        self._assign_motion_trajectories_for_this_process(local_rank, world_size)
        self._assign_motion_buffer_for_envs()
        # TODO: Step: store interaction information (with terrain or rigidobjects) if needed.
        # wait for events to match with the entities in the scene.

    def _initialize_robot_kinematics(self):
        """从 URDF 构建 FK 链，并建立 Isaac DOF 顺序到 pytorch_kinematics 顺序的映射。"""
        # 读取 URDF 并构造 kinematics chain。
        with open(self.cfg.robot_model_path) as f:
            self._robot_kinematics_chain = pk.build_chain_from_urdf(f.read()).to(dtype=torch.float, device=self.device)
        # joint_pos_pk = joint_pos_isaac[_joint_order_isaac_to_pk]
        # 初始化映射为 -1，用于检查是否有未匹配关节。
        self._joint_order_isaac_to_pk = torch.ones(self._view.max_dofs, device=self.device, dtype=torch.long) * -1
        for joint_i, joint_name in enumerate(self._robot_kinematics_chain.get_joint_parameter_names()):
            # URDF 中的每个 FK 关节必须能在 Isaac articulation DOF 名称中找到。
            if not joint_name in self.isaac_joint_names:
                raise RuntimeError(
                    f"Joint name {joint_name} in the robot kinematics chain is not found in the physics simulation"
                    " view."
                )

            # 记录 pytorch_kinematics 第 joint_i 个关节对应 Isaac 中哪个 DOF。
            joint_idx_isaac = self.isaac_joint_names.index(joint_name)
            self._joint_order_isaac_to_pk[joint_i] = joint_idx_isaac
        # TODO: Considering tracking link is already known from config,
        # forward kinematics can be accelerated by ONNX or JIT.

    def _reset_motion_buffers(self, env_ids: Sequence[int] | torch.Tensor):
        """重置与 env_ids 相关的各个 motion buffer。"""
        for name in self._motion_buffers.keys():
            # 找到当前 buffer 负责的 env slice。
            env_ids_assignment = self._motion_buffer_assignment[name]
            assert env_ids_assignment.step is None, "Only support continuous env_ids assignment for now."
            # 只把属于该 buffer 的 env_ids 传进去 reset。
            env_ids_this_buffer_mask = torch.logical_and(
                env_ids >= env_ids_assignment.start, env_ids < env_ids_assignment.stop
            )
            self._motion_buffers[name].reset(
                env_ids=env_ids[env_ids_this_buffer_mask],  # type: ignore
                symmetric_augmentation_mask_buffer=self._env_symmetric_augmentation_mask,
            )

    def _resample_buffer_collate_params(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        """重采样 motion 拼接/整理相关参数，例如 frame_interval_s 和对称增强 mask。

        Resample values for motion collate behaviors for the given env_ids. E.g. frame_interval_s,
        symmetric_augmentation_mask.
        """
        # 如果 frame_interval_s 是范围，并且 env_ids=None，则初始化所有环境的随机帧间隔。
        if env_ids is None and isinstance(self.cfg.frame_interval_s, Sequence):
            self._frame_interval_s = (
                torch.rand(self._view.count, device=self.device)
                * (self.cfg.frame_interval_s[1] - self.cfg.frame_interval_s[0])
                + self.cfg.frame_interval_s[0]
            )
        elif isinstance(self.cfg.frame_interval_s, Sequence):
            # 只为指定环境重采样帧间隔。
            self._frame_interval_s[env_ids] = (
                torch.rand(len(env_ids), device=self.device)  # type: ignore
                * (self.cfg.frame_interval_s[1] - self.cfg.frame_interval_s[0])
                + self.cfg.frame_interval_s[0]
            )
        elif (not hasattr(self, "_frame_interval_s")) and (not isinstance(self.cfg.frame_interval_s, Sequence)):
            # 固定帧间隔：第一次初始化时创建全 env 常数张量。
            self._frame_interval_s = torch.ones(self._view.count, device=self.device) * self.cfg.frame_interval_s
        elif hasattr(self, "_frame_interval_s") and (not isinstance(self.cfg.frame_interval_s, Sequence)):
            pass
        else:
            raise ValueError("Invalid frame_interval_s configuration.")

        # 初始化/重置对称增强 mask；具体哪些 env 做增强由 motion buffer reset 时填写。
        if env_ids is None or not hasattr(self, "_env_symmetric_augmentation_mask"):
            # Specifying whether the symmetric augmentation should be applied to the given env_ids.
            # The values in self._data should be already symmetrically augmented.
            self._env_symmetric_augmentation_mask = torch.zeros(self._view.count, device=self.device, dtype=torch.bool)

    def _resample_update_period(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        """重采样每个环境的 sensor update_period。"""
        if env_ids is None and isinstance(self.cfg.update_period, (list, tuple)):
            # 将列表范围转成每个环境一个 update_period tensor，供 SensorBase 使用。
            self.cfg = copy(self.cfg)
            self.cfg.update_period_range = copy(self.cfg.update_period)
            self.cfg.update_period = (
                torch.ones(
                    self._view.count,
                    device=self.device,
                )
                * self.cfg.update_period[0]
            )
            env_ids = self._ALL_INDICES  # type: ignore

        if isinstance(self.cfg.update_period, torch.Tensor) and self.cfg.update_period_sample_strategy is not None:
            if self.cfg.update_period_sample_strategy == "uniform":
                # 在配置范围内均匀采样更新周期。
                self.cfg.update_period[env_ids] = (
                    torch.rand(
                        len(env_ids),  # type: ignore
                        device=self.device,
                    )
                    * (self.cfg.update_period_range[1] - self.cfg.update_period_range[0])
                    + self.cfg.update_period_range[0]
                )  # type: ignore
            elif self.cfg.update_period_sample_strategy == "uniform_frame_limits":
                # 在 [frame_interval, num_frames * frame_interval] 内采样，保证更新周期不超过参考窗口。
                max_motion_ref_length_s = self.frame_interval_s * self.cfg.num_frames  # (len(env_ids),)
                self.cfg.update_period[env_ids] = (
                    torch.rand(
                        len(env_ids),  # type: ignore
                        device=self.device,
                    )
                    * (max_motion_ref_length_s[env_ids] - self.frame_interval_s[env_ids])
                    + self.frame_interval_s[env_ids]
                )
            else:
                raise ValueError(f"Unknown update_period_sample_strategy: {self.cfg.update_period_sample_strategy}")

    def _assign_motion_trajectories_for_this_process(self, local_rank: int = 0, world_size: int | None = None):
        """按分布式 rank 为当前进程分配 motion 轨迹。

        Assign the motion trajectories for the current process based on the rank_id/world_size.
        `self._motion_buffer_num_trajectories` will be updated. As for the current process, only a subset of
        trajectories will be enabled. Not-used motion buffer (python object) will be deleted.
        """
        if world_size is None or self.cfg.mp_split_method == "None":
            # 单进程或不切分：每个 buffer 启用全部轨迹。
            for buffer in self._motion_buffers.values():
                buffer.enable_trajectories()
        elif self.cfg.mp_split_method == "Even":
            # Even：按 round-robin 将所有轨迹均匀分配给各进程。
            # |----motion1-----|----motion2-----|----motion3-----|----motion4-----|----motion5-----|
            # [123412341234123412341234123412341234123412341234123412341234123412341234123412341234]
            idxs = torch.arange(
                sum(self._motion_buffer_num_trajectories.values()),
                device=self.device,
                dtype=torch.long,
            )
            if len(idxs) % world_size != 0:
                # 为了 reshape 成 (num_chunks, world_size)，丢弃不能整除的尾部。
                idxs = idxs[: -(len(idxs) % world_size)]
            idxs = idxs.reshape(-1, world_size)
            idxs = idxs[:, local_rank]
            buffer_traj_start = 0
            for buffer_name in list(self._motion_buffers.keys()):
                # 将全局轨迹索引切回当前 buffer 的局部轨迹索引。
                buffer = self._motion_buffers[buffer_name]
                buffer_traj_end = buffer.num_trajectories + buffer_traj_start
                idxs_this_buffer = idxs[(idxs >= buffer_traj_start) & (idxs < buffer_traj_end)] - buffer_traj_start
                if len(idxs_this_buffer) > 0:
                    # 当前 rank 在该 buffer 中有轨迹，启用对应轨迹。
                    buffer.enable_trajectories(idxs_this_buffer)
                else:
                    # 当前 rank 没有分到该 buffer 的轨迹，删除该 buffer，节省内存。
                    buffer = self._motion_buffers.pop(buffer_name)
                    del buffer
                buffer_traj_start = buffer_traj_end
        elif self.cfg.mp_split_method == "Segment":
            # Segment：把所有轨迹按连续区间切给各进程。
            # Assuming all trajectories are put in a single sequence, each process will be assigned a segment.
            # |----motion1-----|----motion2-----|----motion3-----|----motion4-----|----motion5-----|
            # |-------------------process1-------------------|-------------------process2----------|
            total_traj_global = sum(self._motion_buffer_num_trajectories.values())
            num_traj_per_process = total_traj_global // world_size
            process_traj_start = num_traj_per_process * local_rank
            process_traj_end = (
                num_traj_per_process * (local_rank + 1) if local_rank < world_size - 1 else total_traj_global
            )
            buffer_traj_start = 0
            for buffer_name in list(self._motion_buffers.keys()):
                # 计算当前进程负责的全局轨迹区间与该 buffer 轨迹区间的交集。
                buffer = self._motion_buffers[buffer_name]
                buffer_traj_end = buffer.num_trajectories + buffer_traj_start
                buffer_slice_start = np.clip(process_traj_start, buffer_traj_start, buffer_traj_end) - buffer_traj_start
                buffer_slice_end = np.clip(process_traj_end, buffer_traj_start, buffer_traj_end) - buffer_traj_start
                if buffer_slice_start < buffer_slice_end:
                    buffer.enable_trajectories(slice(buffer_slice_start, buffer_slice_end))
                else:
                    buffer = self._motion_buffers.pop(buffer_name)
                    del buffer
                buffer_traj_start = buffer_traj_end
        else:
            raise ValueError(f"Unknown mp_split_method: {self.cfg.mp_split_method}")

    def _assign_motion_buffer_for_envs(self):
        """为每个环境分配使用哪个 motion buffer。

        Assign which motion buffer is used for each envs. But defining this at startup stage leads to more stable
        buffer data behavior. It is just like the fixed terrain type in curriculum-based locomotion training setting.
        """
        # 根据每个 buffer 的轨迹数量比例，决定应该分配多少并行环境。
        total_traj = sum(self._motion_buffer_num_trajectories.values())
        traj_ratio_d = {name: num_traj / total_traj for name, num_traj in self._motion_buffer_num_trajectories.items()}
        num_env_assignment_d = {name: int(ratio * self._view.count) for name, ratio in traj_ratio_d.items()}

        # 四舍五入/取整可能导致环境总数不匹配，这里把差额补到最大或最小 buffer。
        if sum(num_env_assignment_d.values()) > self._view.count:
            overflow_num = sum(num_env_assignment_d.values()) - self._view.count
            max_num_env_name = max(num_env_assignment_d.keys(), key=num_env_assignment_d.get)  # type: ignore
            num_env_assignment_d[max_num_env_name] -= overflow_num
        elif sum(num_env_assignment_d.values()) < self._view.count:
            underflow_num = self._view.count - sum(num_env_assignment_d.values())
            min_num_env_name = min(num_env_assignment_d.keys(), key=num_env_assignment_d.get)  # type: ignore
            num_env_assignment_d[min_num_env_name] += underflow_num

        # 生成每个 buffer 对应的连续 env slice。
        self._motion_buffer_assignment: dict[str, slice] = dict()
        start_idx = 0
        for name, num_env in num_env_assignment_d.items():
            self._motion_buffer_assignment[name] = slice(start_idx, start_idx + num_env)
            start_idx += num_env

        # 通知每个 buffer 自己负责哪些 env。
        for name, buffer in self._motion_buffers.items():
            buffer.set_env_ids_assignments(self._motion_buffer_assignment[name])

    """
    Data Augmentation implementations.
    """

    @property
    def _symmetric_augmentation_conditions_met(self) -> bool | torch.Tensor:
        """是否满足执行左右对称增强的所有条件。"""
        return (
            (self.cfg.symmetric_augmentation_joint_mapping is not None)
            and (self.cfg.symmetric_augmentation_joint_reverse_buf is not None)
            and (self.num_link_to_ref == 0 or self.cfg.symmetric_augmentation_link_mapping is not None)
            and self._env_symmetric_augmentation_mask.any()
        )

    def _symmetric_augment_joint_buffer(self, joint_pos_buf: torch.Tensor):
        """对关节位置/速度 buffer 做左右镜像增强，原地修改。

        Symmetrically augment the joint position/velocity buffer, values changed in place.
        Assuming the last dimension is the joint dimension.
        """
        # 根据配置构造每个关节是否反号的张量。
        num_dims = len(joint_pos_buf.shape)
        joint_reverse_buf = torch.tensor(self.cfg.symmetric_augmentation_joint_reverse_buf, device=self.device)
        if num_dims > 1:
            # 将 reverse buffer 扩展到与输入 batch/frame 维可广播。
            for _ in range(num_dims - 1):
                joint_reverse_buf = joint_reverse_buf.unsqueeze(0)
        # 先按左右关节 mapping 重排，再对需要反号的关节乘 -1。
        joint_pos_buf[..., :] = joint_pos_buf[..., self.cfg.symmetric_augmentation_joint_mapping] * joint_reverse_buf
        return joint_pos_buf

    def _symmetric_augment_ang_vel_buffer(self, ang_vel_buf: torch.Tensor):
        """对角速度做相对 x-z 平面的镜像增强，原地修改。

        Symmetrically augment the angular velocity buffer, values changed in place.
        Assuming the last dimension is the angular velocity dimension.
        By mirror w.r.t x-z plane, the y component and z component of angular velocity should be negated.
        """
        # 镜像 y 轴会使角速度 x/z 分量反号。
        ang_vel_buf[..., 0] *= -1
        ang_vel_buf[..., 2] *= -1
        return ang_vel_buf

    def _symmetric_augment_link_pos_buffer(self, link_pos_buf: torch.Tensor):
        """对 link 位置做相对 x-z 平面的镜像增强，原地修改。

        Symmetrically augment the link position/rotation buffer w.r.t x-z plane, values changed in place.
        Assuming the last dimension is the position dimension, the second last dimension is the link dimension.
        """
        # 先按左右 link mapping 重排。
        link_pos_buf[:] = link_pos_buf[..., self.cfg.symmetric_augmentation_link_mapping, :]
        # 再对 y 坐标取反。
        link_pos_buf[..., 1] *= -1
        return link_pos_buf

    def _symmetric_augment_link_quat_buffer(self, link_quat_buf: torch.Tensor):
        """对 link 四元数做相对 x-z 平面的镜像增强，原地修改。

        Symmetrically augment the link quaternion buffer w.r.t x-z plane, values changed in place.
        Assuming the last dimension is the quaternion (w, x, y, z) dimension, the second last dimension is the link dimension.
        """
        # 先按左右 link mapping 重排四元数。
        # from https://stackoverflow.com/questions/32438252/efficient-way-to-apply-mirror-effect-on-quaternion-rotation
        link_quat_buf[:] = link_quat_buf[..., self.cfg.symmetric_augmentation_link_mapping, :]
        # 对 x-z 平面镜像时，四元数 x/z 分量反号。
        link_quat_buf[..., 1] *= -1
        link_quat_buf[..., 3] *= -1
        return link_quat_buf

    def _symmetric_augment_quat_buffer(self, quat_buf: torch.Tensor):
        """对 base 四元数做相对 x-z 平面的镜像增强，原地修改。

        Symmetrically augment the quaternion buffer w.r.t x-z plane, values changed in place.
        Assuming the last dimension is the quaternion (w, x, y, z) dimension.
        """
        # x-z 平面镜像：四元数 x/z 分量反号。
        # from https://stackoverflow.com/questions/32438252/efficient-way-to-apply-mirror-effect-on-quaternion-rotation
        quat_buf[..., 1] *= -1
        quat_buf[..., 3] *= -1
        return quat_buf

    def _symmetric_augment_reference_data(self, data_buf: MotionReferenceData, env_ids: torch.Tensor | slice):
        """对 MotionReferenceData 中所有相关字段做左右镜像增强，原地修改。"""
        # 关节位置/速度：重排左右关节并处理符号。
        data_buf.joint_pos[env_ids] = self._symmetric_augment_joint_buffer(
            data_buf.joint_pos[env_ids],
        )
        data_buf.joint_vel[env_ids] = self._symmetric_augment_joint_buffer(
            data_buf.joint_vel[env_ids],
        )
        # base 位置世界 y 坐标取反。
        data_buf.base_pos_w[env_ids, :, 1] *= -1
        # base 四元数镜像。
        data_buf.base_quat_w[env_ids] = self._symmetric_augment_quat_buffer(
            data_buf.base_quat_w[env_ids],
        )
        # base 线速度 y 分量取反。
        data_buf.base_lin_vel_w[env_ids, :, 1] *= -1
        # base 角速度按镜像规则处理。
        data_buf.base_ang_vel_w[env_ids] = self._symmetric_augment_ang_vel_buffer(
            data_buf.base_ang_vel_w[env_ids],
        )
        # link 世界系/局部系位置与四元数都要按 link mapping 镜像。
        if self.num_link_to_ref > 0:
            data_buf.link_pos_w[env_ids] = self._symmetric_augment_link_pos_buffer(
                data_buf.link_pos_w[env_ids],
            )
            data_buf.link_quat_w[env_ids] = self._symmetric_augment_link_quat_buffer(
                data_buf.link_quat_w[env_ids],
            )
            data_buf.link_pos_b[env_ids] = self._symmetric_augment_link_pos_buffer(
                data_buf.link_pos_b[env_ids],
            )
            data_buf.link_quat_b[env_ids] = self._symmetric_augment_link_quat_buffer(
                data_buf.link_quat_b[env_ids],
            )
            # link 线速度 y 分量取反，角速度按镜像规则处理。
            data_buf.link_lin_vel_b[env_ids, :, :, 1] *= -1
            data_buf.link_ang_vel_b[env_ids] = self._symmetric_augment_ang_vel_buffer(
                data_buf.link_ang_vel_b[env_ids],
            )
            data_buf.link_lin_vel_w[env_ids, :, :, 1] *= -1
            data_buf.link_ang_vel_w[env_ids] = self._symmetric_augment_ang_vel_buffer(
                data_buf.link_ang_vel_w[env_ids],
            )

    """
    Visualization.
    """

    def _find_reference_view(self):
        """查找用于可视化参考机器人的 ArticulationView。"""
        if (
            hasattr(self, "_backend")
            and hasattr(self, "_physics_sim_view")
            and (not self.cfg.reference_prim_path is None)
        ):
            # reference_prim_path 指向场景中另一个“参考机器人”prim。
            self._reference_view: physx.ArticulationView = get_articulation_view(
                self.cfg.reference_prim_path, self._physics_sim_view
            )
            if self._reference_view._backend is None:
                # 找不到 reference view 时删除属性，避免后续误用。
                delattr(self, "_reference_view")
                raise RuntimeError("Failed to find the reference view.")

    def _set_reference_view_state(self):
        """把参考机器人 articulation view 设置到参考状态，用于可视化。"""
        if self.cfg.visualizing_robot_from == "aiming_frame":
            # 使用当前目标帧作为可视化姿态。
            aiming_frame_idx = self.aiming_frame_idx
            robot_pos_w = self.data.base_pos_w[self.ALL_INDICES, aiming_frame_idx].clone()
            robot_quat_w_ = self.data.base_quat_w[self.ALL_INDICES, aiming_frame_idx]
            robot_quat_w = math_utils.convert_quat(robot_quat_w_, to="xyzw")
            robot_joint_pos = self.data.joint_pos[self.ALL_INDICES, aiming_frame_idx]
        elif self.cfg.visualizing_robot_from == "reference_frame":
            # 使用当前时刻 reference_frame 作为可视化姿态。
            robot_pos_w = self.reference_frame.base_pos_w[self.ALL_INDICES, 0].clone()
            robot_quat_w_ = self.reference_frame.base_quat_w[self.ALL_INDICES, 0]
            robot_quat_w = math_utils.convert_quat(robot_quat_w_, to="xyzw")
            robot_joint_pos = self.data.joint_pos[self.ALL_INDICES, 0]
        else:
            raise ValueError(f"Unsupported cfg.visualizing_robot_from: {self.cfg.visualizing_robot_from}")

        # 给参考机器人加可视化偏移，避免和真实机器人完全重叠。
        robot_pos_w[:, 0] += self.cfg.visualizing_robot_offset[0]
        robot_pos_w[:, 1] += self.cfg.visualizing_robot_offset[1]
        robot_pos_w[:, 2] += self.cfg.visualizing_robot_offset[2]

        # 设置参考机器人 root pose。
        root_pose_w = torch.cat([robot_pos_w, robot_quat_w], dim=-1)
        self._reference_view.set_root_transforms(
            root_pose_w,
            indices=self.ALL_INDICES,
        )
        # 可视化体不需要速度，全部置零。
        self._reference_view.set_root_velocities(
            torch.zeros_like(root_pose_w[..., :6]),
            indices=self.ALL_INDICES,
        )

        # 设置参考机器人关节位置。
        self._reference_view.set_dof_positions(
            robot_joint_pos,
            indices=self.ALL_INDICES,
        )
        # 关节速度置零，仅用于显示。
        self._reference_view.set_dof_velocities(
            torch.zeros_like(robot_joint_pos),
            indices=self.ALL_INDICES,
        )

    def _set_debug_vis_impl(self, debug_vis: bool):
        # 控制 marker 可见性；父类只管理 callback，不管理 marker 本身显示隐藏。
        if debug_vis and self.cfg.visualizing_marker_types:
            if not hasattr(self, "_visualizer"):
                self._visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            # 打开 marker 显示。
            self._visualizer.set_visibility(True)
        else:
            if hasattr(self, "_visualizer"):
                self._visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        """调试可视化回调，每帧把参考 root/link marker 和参考机器人同步到当前参考状态。"""
        if self.cfg.visualizing_marker_types:
            if not hasattr(self, "_view") or not hasattr(self, "_visualizer"):
                return
            # 当前应该显示的目标帧。
            aiming_frame_idx = self.aiming_frame_idx

            # 收集不同 marker 类型的位置、姿态和 marker index，最后一次性 visualize。
            pos_list = []
            quat_list = []
            index_list = []

            if "root" in self.cfg.visualizing_marker_types:
                # 显示目标帧 root 坐标系。
                root_pos_w = self.data.base_pos_w[self.ALL_INDICES, aiming_frame_idx]
                root_quat_w = self.data.base_quat_w[self.ALL_INDICES, aiming_frame_idx]
                root_indices = torch.ones(self._view.count, device=self.device, dtype=torch.long) * 0

                pos_list.append(root_pos_w.reshape(-1, 3))
                quat_list.append(root_quat_w.reshape(-1, 4))
                index_list.append(root_indices.reshape(-1))

            if "links" in self.cfg.visualizing_marker_types:
                # 显示目标帧关注 link 的世界系位置/姿态。
                link_pos_w = self.data.link_pos_w[self.ALL_INDICES, aiming_frame_idx]
                link_quat_w = self.data.link_quat_w[self.ALL_INDICES, aiming_frame_idx]
                link_indices = torch.ones(link_pos_w.shape[:2], device=self.device, dtype=torch.long) * 1

                pos_list.append(link_pos_w.reshape(-1, 3))
                quat_list.append(link_quat_w.reshape(-1, 4))
                index_list.append(link_indices.reshape(-1))

            if "relative_links" in self.cfg.visualizing_marker_types:
                # 显示相对世界系 link 参考，用于和当前机器人位置/heading 对齐比较。
                link_pos_w = self.reference_link_pos_relative_w
                link_quat_w = self.reference_link_quat_relative_w
                link_indices = torch.ones(link_pos_w.shape[:2], device=self.device, dtype=torch.long) * 2

                pos_list.append(link_pos_w.reshape(-1, 3))
                quat_list.append(link_quat_w.reshape(-1, 4))
                index_list.append(link_indices.reshape(-1))

            if pos_list:
                # 拼接所有 marker 类型，并按 marker_indices 选择对应 marker 配置。
                pos_w = torch.cat(pos_list, dim=0)
                quat_w = torch.cat(quat_list, dim=0)
                indices = torch.cat(index_list, dim=0)
                self._visualizer.visualize(
                    translations=pos_w,
                    orientations=quat_w,
                    marker_indices=indices,
                )

        if not hasattr(self, "_reference_view"):
            # 若配置了参考机器人 prim，则延迟查找对应 view。
            self._find_reference_view()
        if hasattr(self, "_reference_view"):
            # 每次可视化回调都同步参考机器人状态。
            self._set_reference_view_state()

    def _invalidate_initialize_callback(self, event):
        """Invalidates the scene elements."""
        # 调用父类，清理 SensorBase 内部初始化状态。
        super()._invalidate_initialize_callback(event)
        # 删除 PhysX view，下次初始化时重新创建，避免使用失效 view。
        delattr(self, "_physics_sim_view")
        delattr(self, "_view")
        if hasattr(self, "_reference_view"):
            delattr(self, "_reference_view")
