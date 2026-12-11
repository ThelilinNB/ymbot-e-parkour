"""运动跟随（Shadowing）命令模块。

提供一系列基于运动参考（MotionReferenceManager）的命令类，
这些命令类将参考运动数据转化为可被 policy 观测的命令张量。

命令类层次结构：
- ShadowingCommandBase：所有 shadowing 命令的基类，提供公共属性和方法
- PoseRefCommand：姿态参考命令（位置 + 旋转）
- PositionRefCommand：仅位置参考命令
- RotationRefCommand：仅旋转参考命令
- ProjectedGravityRefCommand：参考帧的重力投影命令
- HeadingRefCommand：仅偏航角（heading）参考命令
- BaseLinVelRefCommand：基座线速度参考命令
- HeadingErrorRefCommand：偏航角误差命令
- BaseHeightRefCommand：基座高度（z轴）参考命令
- JointPosRefCommand：关节位置参考命令
- JointPosErrRefCommand：关节位置误差命令
- JointVelRefCommand：关节速度参考命令
- LinkRefCommand：链接（刚体）状态参考命令
- LinkPosRefCommand：链接位置参考命令
- LinkRotRefCommand：链接旋转参考命令
- LinkPosErrRefCommand：链接位置误差命令
- LinkRotErrRefCommand：链接旋转误差命令
- TimeToTargetCommand：距目标帧时间命令

命令张量形状通常为 (num_envs, num_frames, data_dim)，
其中 num_frames 是运动参考中的帧数（当前帧+未来帧）。
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.physics.tensors.impl.api as physx

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm
from isaaclab.markers.visualization_markers import VisualizationMarkers

import instinctlab.utils.math as instinct_math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from instinctlab.motion_reference import MotionReferenceManager

    from .commands_cfg import (
        BaseHeightRefCommandCfg,
        BaseLinVelRefCommandCfg,
        HeadingErrorRefCommandCfg,
        HeadingRefCommandCfg,
        JointPosErrRefCommandCfg,
        JointPosRefCommandCfg,
        JointVelRefCommandCfg,
        LinkPosErrRefCommandCfg,
        LinkPosRefCommandCfg,
        LinkRefCommandCfg,
        LinkRotErrRefCommandCfg,
        LinkRotRefCommandCfg,
        PoseRefCommandCfg,
        PositionRefCommandCfg,
        ProjectedGravityRefCommandCfg,
        RotationRefCommandCfg,
        ShadowingCommandBaseCfg,
        TimeToTargetCommandCfg,
    )


class ShadowingCommandBase(CommandTerm):
    """运动跟随命令基类。

    该基类统一接入 MotionReferenceManager，并提供命令张量、mask、目标帧索引
    和调试可视化的公共逻辑。具体命令只需要实现如何把参考数据写入
    ``self._command``。
    """

    cfg: ShadowingCommandBaseCfg

    def __init__(self, cfg: ShadowingCommandBaseCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # 初始化 IsaacLab 的 CommandTerm，注册环境、设备、指标等基础状态。
        super().__init__(cfg, env)

        # motion reference 在 scene 中作为一个 manager/sensor 暴露，命令项只读其数据。
        self._motion_reference: MotionReferenceManager = env.scene[cfg.motion_reference.name]
        # 子类会根据自身输出维度分配具体张量；这里先保留类型占位。
        self._command: torch.Tensor = None  # override in the child class # type: ignore
        self._mask: torch.Tensor = None  # override in the child class # type: ignore

    @property
    def command(self) -> torch.Tensor:
        """返回未展平的命令张量。

        若 ``current_state_command`` 为 True，会把当前机器人状态作为最后一帧
        拼接到参考序列后面。
        """
        if self.cfg.current_state_command:
            return torch.cat([self._command, self._current_state], dim=1)
        return self._command  # type: ignore

    @property
    def mask(self) -> torch.Tensor:
        """Return the mask for the command tensor.
        ## NOTE:
            The mask should return an additional ones in time dimension if the current_state_command is True.
        """
        raise NotImplementedError(
            "The mask property is not implemented in the base class.",
        )

    @property
    def ALL_INDICES(self):
        """代理 motion reference 的批量环境索引，用于 ``command[ALL_INDICES, frame_idx]``。"""
        return self._motion_reference.ALL_INDICES

    @property
    def aiming_frame_idx(self):
        """代理 motion reference 当前需要跟踪的目标帧索引。

        ## NOTE:
            a fun feature, when aiming_frame_idx becomes -1 (invalid), command_term.command[ALL_INDICES, aiming_frame_idx]
            will return the last frame of the motion reference (aka current state).
        """
        return self._motion_reference.aiming_frame_idx

    @property
    def link_of_interests(self) -> Sequence[str] | None:
        """Return the link of interest in the motion reference."""
        return self._motion_reference.cfg.link_of_interests

    @property
    def time_to_aiming_frame(self) -> torch.Tensor:
        """A proxy property to access the time to the aiming frame of the motion reference."""
        return self._motion_reference.time_to_aiming_frame

    @property
    def _motion_reference_updated_env_ids(self) -> Sequence[int] | torch.Tensor:
        """返回本次 motion reference 已更新、因此需要同步命令的环境编号。

        Motion reference 作为 sensor 可能在仿真步内部刷新；命令项每个 env step
        只更新一次，因此用 time_passed_from_update 判断哪些环境刚刷新过。
        """
        return torch.where(self._motion_reference.time_passed_from_update < (self._env.step_dt - 1e-6))[0]

    def _update_metrics(self):
        """Update the metrics based on the motion reference and time."""
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        """Does not depend on the command term. self._command always depend on motion reference."""
        pass

    def _update_command(self):
        """根据 motion reference 的当前数据刷新命令缓存。"""
        self._motion_reference.data  # trigger the update of the motion reference data

        # 实时模式下所有环境都重算；否则只更新刚刷新了 motion reference 的环境。
        if getattr(self.cfg, "realtime_mode", False):
            env_ids = self._motion_reference.ALL_INDICES
        else:
            env_ids = self._motion_reference_updated_env_ids
        if len(env_ids) > 0:
            self._update_command_by_env_ids(env_ids)
        if getattr(self, "_visualizer", None) is not None:
            self._compute_debug_vis_data()

    def reset(self, env_ids: Sequence[int] | None = None):
        """环境 reset 时立即用新的 motion reference 初始化对应命令。"""
        self._update_command_by_env_ids(env_ids)
        return {}  # no metrics to return, override if needed.

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        """Update the command based on the motion reference and time, for the given environment indices."""
        raise NotImplementedError

    def _debug_vis_callback(self, event):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        if debug_vis and (getattr(self.cfg, "visualizer_cfg", None) is not None):
            if not hasattr(self, "_visualizer"):
                self._visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            # set their visibility to true
            self._visualizer.set_visibility(True)
        else:
            if hasattr(self, "_visualizer"):
                self._visualizer.set_visibility(False)

    def _compute_debug_vis_data(self):
        """Compute and update the data for visualization."""
        pass


class PoseRefCommand(ShadowingCommandBase):
    """基座位姿参考命令。

    输出每个未来参考帧相对锚定坐标系的位置和旋转，旋转编码由
    ``rotation_mode`` 决定。
    """

    cfg: PoseRefCommandCfg

    def __init__(self, cfg: PoseRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        # 兼容旧配置中用 bool 表示 realtime_mode 的写法。
        if isinstance(self.cfg.realtime_mode, bool):
            self.cfg.realtime_mode = int(self.cfg.realtime_mode)
        # 根据旋转表示法决定每帧命令维度：3 个位置维度 + 旋转维度。
        if self.cfg.rotation_mode == "quaternion":
            data_dims = (3 + 4,)
        elif self.cfg.rotation_mode in ["axis_angle", "euler"]:
            data_dims = (3 + 3,)
        elif self.cfg.rotation_mode == "tannorm":
            data_dims = (3 + 6,)
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, *data_dims),
            device=self.device,
        )  # (n_envs, num_frames, 3 + (4 or 3))
        self._mask = torch.ones(
            (
                self.num_envs,
                self._motion_reference.num_frames,
                4,
            ),  # (plane mask, height mask, orientation mask, heading mask)
            device=self.device,
            dtype=torch.bool,
        )
        # current_state_command 会额外提供“当前机器人状态”这一帧，便于 policy 对齐参考与自身状态。
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, 4),  # (plane mask, height mask, orientation mask, heading mask)
                device=self.device,
                dtype=torch.bool,
            )
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # mask 同时考虑命令自身开关、motion reference 帧有效性，以及数据源中各字段的可用性。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask[..., 0] = torch.logical_and(mask[..., 0], self._motion_reference.data.base_pos_plane_mask)
        mask[..., 1] = torch.logical_and(mask[..., 1], self._motion_reference.data.base_pos_height_mask)
        mask[..., 2] = torch.logical_and(mask[..., 2], self._motion_reference.data.base_orientation_mask)
        mask[..., 3] = torch.logical_and(mask[..., 3], self._motion_reference.data.base_heading_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command(self):
        """根据实时模式刷新位姿命令。"""
        self._motion_reference.data  # trigger the update of the motion reference data

        # realtime_mode == 1 时，位置和旋转都随当前机器人状态实时更新。
        if self.cfg.realtime_mode == 1:
            env_ids = self._motion_reference.ALL_INDICES
        else:
            env_ids = self._motion_reference_updated_env_ids
        if len(env_ids) > 0:
            self._update_command_by_env_ids(env_ids)
        if getattr(self, "_visualizer", None) is not None:
            self._compute_debug_vis_data()

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 选择用于表达局部参考的锚定坐标系，并求其逆变换。
        if self.cfg.anchor_frame == "robot":
            anchor_pos_w_inv, anchor_quat_w_inv = math_utils.subtract_frame_transforms(
                self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w[env_ids],
                self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids],
            )
        elif self.cfg.anchor_frame == "reference":
            anchor_pos_w_inv, anchor_quat_w_inv = math_utils.subtract_frame_transforms(
                self._motion_reference.data.base_pos_w[env_ids, 0],
                self._motion_reference.data.base_quat_w[env_ids, 0],
            )
        self._command[env_ids, :, :3] = math_utils.transform_points(
            self._motion_reference.data.base_pos_w[env_ids],
            anchor_pos_w_inv,
            anchor_quat_w_inv,
        )

        # realtime_mode == -1 时只实时更新旋转，位置仍沿用 motion reference 刷新节奏。
        if self.cfg.realtime_mode == -1:
            env_ids = self._motion_reference.ALL_INDICES
        # 将参考 base 旋转转换到锚定坐标系下，再按配置编码到命令张量。
        base_quat_b = math_utils.quat_mul(
            anchor_quat_w_inv.unsqueeze(1).expand(-1, self._motion_reference.num_frames, -1),
            self._motion_reference.data.base_quat_w[env_ids],
        )
        if self.cfg.rotation_mode == "quaternion":
            self._command[env_ids, :, 3:7] = base_quat_b
        elif self.cfg.rotation_mode == "axis_angle":
            self._command[env_ids, :, 3:6] = math_utils.axis_angle_from_quat(base_quat_b)
        elif self.cfg.rotation_mode == "euler":
            base_quat_b_ = base_quat_b.flatten(0, 1)
            euler_b_ = torch.stack(math_utils.euler_xyz_from_quat(base_quat_b_), dim=-1)
            self._command[env_ids, :, 3:6] = euler_b_.view(self._command[env_ids, :, 3:6].shape)
        elif self.cfg.rotation_mode == "tannorm":
            self._command[env_ids, :, 3:9] = instinct_math_utils.quat_to_tan_norm(base_quat_b)

        # 无效或未标注的分量置零，避免 policy/reward 使用不存在的参考信息。
        self._command[env_ids, :, :3] *= torch.logical_or(
            self._motion_reference.data.base_pos_height_mask[env_ids],
            self._motion_reference.data.base_pos_plane_mask[env_ids],
        ).unsqueeze(-1) * self._mask[env_ids, :, 0:2].any(dim=-1, keepdim=True)
        self._command[env_ids, :, 3:] *= torch.logical_or(
            self._motion_reference.data.base_orientation_mask[env_ids],
            self._motion_reference.data.base_heading_mask[env_ids],
        ).unsqueeze(-1) * self._mask[env_ids, :, 2:4].any(dim=-1, keepdim=True)
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1)

        if self.cfg.current_state_command:
            # 在机器人局部系中，当前相对位姿为零平移 + 单位旋转；不同编码下填入对应单位旋转。
            if self.cfg.rotation_mode == "quaternion":
                self._current_state[env_ids, :, 3] = 1.0
            elif self.cfg.rotation_mode in ["axis_angle", "euler"]:
                pass
            elif self.cfg.rotation_mode == "tannorm":
                self._current_state[env_ids, :, 3:9] = 0
                self._current_state[env_ids, :, 3] = 1
                self._current_state[env_ids, :, 8] = 1

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_vis_pose_ref_pos_w"):
            return
        self._visualizer.visualize(
            translations=self._vis_pose_ref_pos_w,
            orientations=self._vis_pose_ref_quat_w,
        )

    def _compute_debug_vis_data(self):
        root_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w
        root_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w

        # 命令在机器人局部坐标系中定义；为了可视化，需要把目标帧变回世界坐标系。
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        keyframe_command = self._command[ALL_INDICES, aiming_frame_idx]
        pose_ref_pos_w = math_utils.transform_points(
            keyframe_command[:, :3].unsqueeze(1),
            root_pos_w,
            root_quat_w,
        ).squeeze(1)
        if self.cfg.rotation_mode == "quaternion":
            pose_ref_quat_w = math_utils.quat_mul(
                root_quat_w,
                keyframe_command[:, 3:7],
            )
        elif self.cfg.rotation_mode == "axis_angle":
            pose_ref_quat_b = math_utils.quat_from_angle_axis(
                torch.norm(keyframe_command[:, 3:6], dim=-1),
                keyframe_command[:, 3:6],
            )
            pose_ref_quat_w = math_utils.quat_mul(
                root_quat_w,
                pose_ref_quat_b,
            )
        elif self.cfg.rotation_mode == "euler":
            pose_ref_quat_b = math_utils.quat_from_euler_xyz(
                keyframe_command[:, 3],
                keyframe_command[:, 4],
                keyframe_command[:, 5],
            )
            pose_ref_quat_w = math_utils.quat_mul(
                root_quat_w,
                pose_ref_quat_b,
            )
        elif self.cfg.rotation_mode == "tannorm":
            pose_ref_quat_b = instinct_math_utils.tan_norm_to_quat(keyframe_command[:, 3:9])
            pose_ref_quat_w = math_utils.quat_mul(
                root_quat_w,
                pose_ref_quat_b,
            )
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")
        self._vis_pose_ref_pos_w = pose_ref_pos_w
        self._vis_pose_ref_quat_w = pose_ref_quat_w


class PositionRefCommand(ShadowingCommandBase):
    """基座位置参考命令。

    只输出参考 base 的位置，可通过不同 anchor_frame 选择机器人坐标系、参考
    坐标系或二者混合坐标系。
    """

    cfg: PositionRefCommandCfg

    def __init__(self, cfg: PositionRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        # 兼容历史配置：bool 会被转换为 0/1。
        if isinstance(self.cfg.realtime_mode, bool):
            self.cfg.realtime_mode = int(self.cfg.realtime_mode)
        # 位置命令每帧固定为 xyz 三维。
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, 3),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, 2),  # (plane mask, height mask)
            device=self.device,
            dtype=torch.bool,
        )
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, 3),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, 2),  # (plane mask, height mask)
                device=self.device,
                dtype=torch.bool,
            )
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 平面位置和高度分别有独立 mask，便于只跟踪 xy 或只跟踪 z。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask[..., 0] = torch.logical_and(mask[..., 0], self._motion_reference.data.base_pos_plane_mask)
        mask[..., 1] = torch.logical_and(mask[..., 1], self._motion_reference.data.base_pos_height_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 不同 anchor_frame 决定位置参考如何被投影到局部坐标系。
        if self.cfg.anchor_frame == "robot":
            anchor_pos_w_inv, anchor_quat_w_inv = math_utils.subtract_frame_transforms(
                self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w[env_ids],
                self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids],
            )
        elif self.cfg.anchor_frame == "reference":
            anchor_pos_w_inv, anchor_quat_w_inv = math_utils.subtract_frame_transforms(
                self._motion_reference.reference_frame.base_pos_w[env_ids, 0],
                self._motion_reference.reference_frame.base_quat_w[env_ids, 0],
            )
        elif self.cfg.anchor_frame == "ref_rot_robot_pos":
            anchor_pos_w_inv, anchor_quat_w_inv = math_utils.subtract_frame_transforms(
                self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w[env_ids],
                self._motion_reference.data.base_quat_w[env_ids, 0],
            )
        elif self.cfg.anchor_frame == "ref_pos_robot_rot":
            anchor_pos_w_inv, anchor_quat_w_inv = math_utils.subtract_frame_transforms(
                self._motion_reference.data.base_pos_w[env_ids, 0],
                self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids],
            )
        # 坐标变换后再叠加位置相关 mask，未标注的参考位置会被清零。
        self._command[env_ids] = (
            math_utils.transform_points(
                self._motion_reference.data.base_pos_w[env_ids],
                anchor_pos_w_inv,
                anchor_quat_w_inv,
            )
            * torch.logical_or(
                self._motion_reference.data.base_pos_height_mask[env_ids],
                self._motion_reference.data.base_pos_plane_mask[env_ids],
            ).unsqueeze(-1)
            * self._mask[env_ids].any(dim=-1, keepdim=True)
        )

    def _debug_vis_callback(self, event):
        robot_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w
        robot_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w
        # 可视化时把局部位置参考还原到世界坐标系中的点。
        _vis_point_w: torch.tensor = math_utils.transform_points(
            self._command,  # (num_envs, num_frames, 3)
            robot_pos_w,
            robot_quat_w,
        )  # (num_envs, num_frames, 3)
        _scales = torch.ones_like(_vis_point_w)
        _scales[:, 1:] *= 0.5
        self._visualizer.visualize(
            translations=_vis_point_w.flatten(0, 1),
            scales=_scales.flatten(0, 1),
        )


class RotationRefCommand(ShadowingCommandBase):
    """基座旋转参考命令。

    只包含 pose command 中的旋转部分，可输出 base 局部系下的相对旋转或世界系
    绝对旋转。
    """

    cfg: RotationRefCommandCfg

    def __init__(self, cfg: RotationRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class."""
        super().__init__(cfg, env)
        # 兼容历史配置：bool 会被转换为 0/1。
        if isinstance(self.cfg.realtime_mode, bool):
            self.cfg.realtime_mode = int(self.cfg.realtime_mode)
        # 根据旋转表示方式分配命令维度。
        if self.cfg.rotation_mode == "quaternion":
            data_dims = (4,)
        elif self.cfg.rotation_mode in ["axis_angle", "euler"]:
            data_dims = (3,)
        elif self.cfg.rotation_mode == "tannorm":
            data_dims = (6,)
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, *data_dims),
            device=self.device,
        )  # (n_envs, num_frames, 3 + (4 or 3))
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, 2),  # (orientation mask, heading mask)
            device=self.device,
            dtype=torch.bool,
        )
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, 2),  # (orientation mask, heading mask)
                device=self.device,
                dtype=torch.bool,
            )
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 旋转和 heading 使用独立 mask，便于参考数据只约束其中一部分。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask[..., 0] = torch.logical_and(mask[..., 0], self._motion_reference.data.base_orientation_mask)
        mask[..., 1] = torch.logical_and(mask[..., 1], self._motion_reference.data.base_heading_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 机器人当前 root 旋转的逆，用于把世界系参考转换为 base 局部相对旋转。
        _, robot_quat_w_inv = math_utils.subtract_frame_transforms(
            self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w[env_ids],
            self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids],
        )

        if self.cfg.in_base_frame:
            # 输出相对当前机器人 base 的旋转参考。
            quat_reference = math_utils.quat_mul(
                robot_quat_w_inv.unsqueeze(1).expand(-1, self._motion_reference.num_frames, -1),
                self._motion_reference.data.base_quat_w[env_ids],
            )
        else:
            # 输出世界系中的参考旋转。
            quat_reference = self._motion_reference.data.base_quat_w[env_ids]

        # 按 rotation_mode 将四元数参考编码成 policy 需要的表示。
        if self.cfg.rotation_mode == "quaternion":
            self._command[env_ids] = quat_reference
        elif self.cfg.rotation_mode == "axis_angle":
            self._command[env_ids] = math_utils.axis_angle_from_quat(quat_reference)
        elif self.cfg.rotation_mode == "euler":
            quat_reference_ = quat_reference.flatten(0, 1)
            euler_ = torch.stack(math_utils.euler_xyz_from_quat(quat_reference_), dim=-1)
            self._command[env_ids] = euler_.view(self._command[env_ids].shape)
        elif self.cfg.rotation_mode == "tannorm":
            self._command[env_ids] = instinct_math_utils.quat_to_tan_norm(quat_reference)

        # 只有 orientation 或 heading 有效时才保留旋转参考。
        self._command[env_ids] *= torch.logical_or(
            self._motion_reference.data.base_orientation_mask[env_ids],
            self._motion_reference.data.base_heading_mask[env_ids],
        ).unsqueeze(-1) * self._mask[env_ids].any(dim=-1, keepdim=True)
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1)

        if self.cfg.current_state_command and self.cfg.in_base_frame:
            # base 局部系下的当前旋转误差是单位旋转。
            if self.cfg.rotation_mode == "quaternion":
                self._current_state[env_ids, :, 0] = 1.0
            elif self.cfg.rotation_mode in ["axis_angle", "euler"]:
                pass
            elif self.cfg.rotation_mode == "tannorm":
                self._current_state[env_ids, :, :] = 0
                self._current_state[env_ids, :, 0] = 1
                self._current_state[env_ids, :, 5] = 1
        if self.cfg.current_state_command and not self.cfg.in_base_frame:
            # 世界系模式下，额外当前帧应直接使用机器人当前世界姿态。
            robot_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids]
            if self.cfg.rotation_mode == "quaternion":
                self._current_state[env_ids, :, :] = robot_quat_w.unsqueeze(1)
            elif self.cfg.rotation_mode in "axis_angle":
                self._current_state[env_ids, :, :] = math_utils.axis_angle_from_quat(robot_quat_w).unsqueeze(1)
            elif self.cfg.rotation_mode == "euler":
                self._current_state[env_ids, :, :] = math_utils.euler_xyz_from_quat(robot_quat_w).unsqueeze(1)
            elif self.cfg.rotation_mode == "tannorm":
                self._current_state[env_ids, :, :] = instinct_math_utils.quat_to_tan_norm(robot_quat_w).unsqueeze(1)

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_vis_quat_reference_w"):
            return
        self._visualizer.visualize(
            translations=self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w,
            orientations=self._vis_quat_reference_w,
        )

    def _compute_debug_vis_data(self):
        root_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w

        # 调试可视化需要世界系旋转；若命令是 base 局部系，则乘回当前 root 旋转。
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        keyframe_command = self._command[ALL_INDICES, aiming_frame_idx]
        if self.cfg.rotation_mode == "quaternion":
            quat_reference = keyframe_command[:]
        elif self.cfg.rotation_mode == "axis_angle":
            quat_reference = math_utils.quat_from_angle_axis(
                torch.norm(keyframe_command, dim=-1),
                keyframe_command,
            )
        elif self.cfg.rotation_mode == "euler":
            quat_reference = math_utils.quat_from_euler_xyz(
                keyframe_command[..., 0],
                keyframe_command[..., 1],
                keyframe_command[..., 2],
            )
        elif self.cfg.rotation_mode == "tannorm":
            quat_reference = instinct_math_utils.tan_norm_to_quat(keyframe_command)
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")
        if self.cfg.in_base_frame:
            quat_reference = math_utils.quat_mul(
                root_quat_w,
                quat_reference,
            )
        self._vis_quat_reference_w = quat_reference


class ProjectedGravityRefCommand(ShadowingCommandBase):
    """参考 base 坐标系下的重力投影命令。

    该命令常用于学习 roll/pitch 姿态：无需直接输出欧拉角，而是输出重力方向在
    参考 base 坐标系中的投影。
    """

    cfg: ProjectedGravityRefCommandCfg

    def __init__(self, cfg: ProjectedGravityRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # 初始化基础命令项，并从 PhysX 读取仿真世界的重力方向。
        super().__init__(cfg, env)
        physics_sim_view = physx.create_simulation_view("torch")
        physics_sim_view.set_subspace_roots("/")
        gravity = physics_sim_view.get_gravity()
        # Convert to direction vector
        gravity_dir = torch.tensor((gravity[0], gravity[1], gravity[2]), device=self.device)
        gravity_dir = math_utils.normalize(gravity_dir.unsqueeze(0)).squeeze(0)
        self.GRAVITY_VEC_W = math_utils.normalize(
            torch.tensor(
                (gravity[0], gravity[1], gravity[2]),
                device=self.device,
            ).unsqueeze(0)
        ).expand(
            self.num_envs, -1
        )  # (num_envs, 3)
        # 每帧输出一个 3D 单位向量：世界重力方向投影到参考 base 坐标系后的结果。
        self._command = torch.zeros(
            (self.num_envs, self._motion_reference.num_frames, 3),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, 1),  # (orientation mask)
            device=self.device,
            dtype=torch.bool,
        )
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, 3),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, 1),  # (orientation mask)
                device=self.device,
                dtype=torch.bool,
            )
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 只有参考姿态有效时，重力投影才有意义。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask[..., 0] = torch.logical_and(mask[..., 0], self._motion_reference.data.base_orientation_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        """Update the command for the given environment indices."""
        # 获取参考 base 姿态，并把世界重力方向转入该 base 坐标系。
        base_quat_w = self._motion_reference.data.base_quat_w[env_ids]
        self._command[env_ids] = math_utils.quat_apply_inverse(base_quat_w, self.GRAVITY_VEC_W[env_ids].unsqueeze(1))
        # 应用姿态有效性、帧有效性和命令自身 mask。
        self._command[env_ids] *= self._motion_reference.data.base_orientation_mask[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._mask[env_ids]
        if self.cfg.current_state_command:
            self._current_state[env_ids] = (
                self._env.scene[self.cfg.asset_cfg.name].data.projected_gravity_b[env_ids].unsqueeze(1)
            )
        if hasattr(self, "_visualizer"):
            _quat_ref = self._motion_reference.data.base_quat_w[
                env_ids, self._motion_reference.aiming_frame_idx[env_ids]
            ]
            self.compute_rollpitch_ref(env_ids, _quat_ref)

    def compute_rollpitch_ref(self, env_ids, _quat_ref):
        # 可视化只需要 roll/pitch；yaw 使用当前机器人 heading，以便 marker 更直观。
        _roll_ref, _pitch_ref = math_utils.euler_xyz_from_quat(_quat_ref)[:2]
        _roll_ref = math_utils.wrap_to_pi(_roll_ref)
        _pitch_ref = math_utils.wrap_to_pi(_pitch_ref)
        if not hasattr(self, "_roll_ref"):
            self._roll_ref = torch.zeros(self._command.shape[0], device=self.device)
        if not hasattr(self, "_pitch_ref"):
            self._pitch_ref = torch.zeros(self._command.shape[0], device=self.device)
        self._roll_ref[env_ids] = _roll_ref
        self._pitch_ref[env_ids] = _pitch_ref

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_roll_ref") or not hasattr(self, "_pitch_ref"):
            return
        marker_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w.clone()
        marker_pos_w[:, 2] += 1.2  # raise the position for visualization
        robot_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w
        robot_heading_w = math_utils.euler_xyz_from_quat(robot_quat_w)[2]  # (num_envs,)
        marker_orientations = math_utils.quat_from_euler_xyz(
            self._roll_ref,  # roll
            self._pitch_ref,  # pitch
            robot_heading_w,  # yaw
        )
        scales = torch.ones_like(marker_pos_w[:, :3])  # scale for visualization
        scales[:, 0] = 0.5  # set the scale for the x-axis
        scales[:, 1] = 0.5  # set the scale for the y-axis
        scales[:, 2] = 0.1  # set the scale for the z-axis
        self._visualizer.visualize(
            translations=marker_pos_w,
            orientations=marker_orientations,
            scales=scales,
        )


class HeadingRefCommand(ShadowingCommandBase):
    """参考 heading/yaw 命令。

    从参考 base 四元数中提取 yaw 角，输出形状为
    ``(num_envs, num_frames, 1)``。
    """

    cfg: HeadingRefCommandCfg

    def __init__(self, cfg: HeadingRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # 初始化基础命令项，并为每个参考帧分配一个 yaw 标量。
        super().__init__(cfg, env)
        # generate the command tensor buffer
        self._command = torch.zeros(
            (self.num_envs, self._motion_reference.num_frames, 1),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, 1),  # (heading mask)
            device=self.device,
            dtype=torch.bool,
        )
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, 1),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, 1),  # (heading mask)
                device=self.device,
                dtype=torch.bool,
            )
        self.metrics["error_heading"] = torch.zeros(self.num_envs, device=self.device)
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # heading mask 独立于完整 orientation mask，允许数据只约束 yaw。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask[..., 0] = torch.logical_and(mask[..., 0], self._motion_reference.data.base_heading_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_metrics(self):
        # 统计当前机器人 yaw 与目标帧 yaw 的绝对误差，供日志观察跟踪质量。
        robot_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w
        robot_heading_w = math_utils.euler_xyz_from_quat(robot_quat_w)[2]  # (num_envs,)
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        heading_command_w = self._command[ALL_INDICES, aiming_frame_idx].squeeze(-1)  # (num_envs,)
        heading_error = torch.abs(math_utils.wrap_to_pi(heading_command_w - robot_heading_w))
        self.metrics["error_heading"] = heading_error

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        """Update the command for the given environment indices."""
        # 从参考 base 姿态中提取 yaw，并 wrap 到 [-pi, pi]。
        base_quat_w = self._motion_reference.data.base_quat_w[env_ids]
        self._command[env_ids] = math_utils.wrap_to_pi(
            math_utils.euler_xyz_from_quat(base_quat_w.reshape(-1, 4))[2]
        ).reshape(-1, self._motion_reference.num_frames, 1)
        # 无 heading 标注或无效帧会被清零。
        self._command[env_ids] *= self._motion_reference.data.base_heading_mask[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._mask[env_ids]
        if self.cfg.current_state_command:
            self._current_state[env_ids] = (
                math_utils.wrap_to_pi(
                    math_utils.euler_xyz_from_quat(self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids])[
                        2
                    ]
                )
                .unsqueeze(-1)
                .unsqueeze(-1)
            )

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_vis_heading_ref"):
            return
        base_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.8
        scales = torch.ones_like(base_pos_w)  # scale for visualization
        scales[:, 0] = 4.0  # set the scale for the heading arrow
        scales[:, 1] = 1.0  # set the scale for the heading arrow
        scales[:, 2] = 0.1  # set the scale for the heading arrow
        # 用箭头显示目标 heading 方向。
        self._visualizer.visualize(translations=base_pos_w, orientations=self._vis_heading_ref, scales=scales)

    def _compute_debug_vis_data(self):
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        heading_command_w = self._command[ALL_INDICES, aiming_frame_idx].squeeze(-1)  # (num_envs,)
        # get the quaternion to represent the heading
        heading_quat = math_utils.quat_from_euler_xyz(
            torch.zeros_like(heading_command_w),  # pitch
            torch.zeros_like(heading_command_w),  # roll
            heading_command_w,  # yaw
        )
        heading_quat = math_utils.normalize(heading_quat)  # normalize the quaternion
        self._vis_heading_ref = heading_quat


class HeadingErrorRefCommand(ShadowingCommandBase):
    """heading 误差命令。

    与 HeadingRefCommand 不同，这里输出的是目标 yaw 相对当前机器人 yaw 的误差，
    因此更适合作为局部控制输入。
    """

    cfg: HeadingErrorRefCommandCfg

    def __init__(self, cfg: HeadingErrorRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # 初始化基础命令项；_target_heading 用于保存绝对目标 yaw，便于指标和可视化。
        super().__init__(cfg, env)
        # generate the command tensor buffer
        self._command = torch.zeros(
            (self.num_envs, self._motion_reference.num_frames, 1),
            device=self.device,
        )
        self._target_heading = torch.zeros(
            (self.num_envs, self._motion_reference.num_frames, 1),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, 1),  # (heading mask)
            device=self.device,
            dtype=torch.bool,
        )
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, 1),
                device=self.device,
            )
        self.metrics["error_heading"] = torch.zeros(self.num_envs, device=self.device)
        self._update_command()

    def _update_metrics(self):
        # 指标仍然使用绝对目标 yaw 与当前 yaw 的差值，便于和 HeadingRefCommand 对齐。
        robot_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w
        robot_heading_w = math_utils.euler_xyz_from_quat(robot_quat_w)[2]  # (num_envs,)
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        heading_command_w = self._target_heading[ALL_INDICES, aiming_frame_idx].squeeze(-1)  # (num_envs,)
        heading_error = torch.abs(math_utils.wrap_to_pi(heading_command_w - robot_heading_w))
        self.metrics["error_heading"] = heading_error

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        """Update the command for the given environment indices."""
        if len(env_ids) == 0:
            return
        # 先得到参考帧的绝对 yaw，再减去当前机器人 yaw 得到局部误差命令。
        base_quat_w = self._motion_reference.data.base_quat_w[env_ids]
        self._target_heading[env_ids] = math_utils.wrap_to_pi(
            math_utils.euler_xyz_from_quat(base_quat_w.reshape(-1, 4))[2]
        ).reshape(-1, self._motion_reference.num_frames, 1)
        # 当前机器人 yaw 会随实时状态变化，因此 realtime_mode 通常设为 True。
        robot_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids]
        robot_heading_w = math_utils.euler_xyz_from_quat(robot_quat_w)[2]  # (num_envs,)
        # wrap_to_pi 保证误差走最短角距离。
        self._command[env_ids] = math_utils.wrap_to_pi(
            self._target_heading[env_ids] - robot_heading_w.unsqueeze(1).unsqueeze(1)
        )
        # apply the mask
        self._command[env_ids] *= self._motion_reference.data.base_heading_mask[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._mask[env_ids]

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_vis_heading_ref"):
            return
        base_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.8
        scales = torch.ones_like(base_pos_w)  # scale for visualization
        scales[:, 0] = 4.0  # set the scale for the heading arrow
        scales[:, 1] = 1.0  # set the scale for the heading arrow
        scales[:, 2] = 0.1  # set the scale for the heading arrow
        # visualize the heading reference
        self._visualizer.visualize(translations=base_pos_w, orientations=self._vis_heading_ref, scales=scales)

    def _compute_debug_vis_data(self):
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        heading_command_w = self._target_heading[ALL_INDICES, aiming_frame_idx].squeeze(-1)  # (num_envs,)
        # get the quaternion to represent the heading
        heading_quat = math_utils.quat_from_euler_xyz(
            torch.zeros_like(heading_command_w),  # pitch
            torch.zeros_like(heading_command_w),  # roll
            heading_command_w,  # yaw
        )
        heading_quat = math_utils.normalize(heading_quat)  # normalize the quaternion
        self._vis_heading_ref = heading_quat


class BaseHeightRefCommand(ShadowingCommandBase):
    """基座高度参考命令。

    只输出参考 base 的 z 坐标，适合用作高度跟踪命令。

    NOTE: Current implementation only refer to the motion reference directly. May lead to error if the terrain is not zero-flat-ground.
    """

    cfg: BaseHeightRefCommandCfg

    def __init__(self, cfg: BaseHeightRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # 初始化基础命令项，并为每帧分配一个高度标量。
        super().__init__(cfg, env)
        # generate the command tensor buffer
        data_dims = (1,)
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, *data_dims),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, 1),  # (height mask)
            device=self.device,
            dtype=torch.bool,
        )
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, 1),  # (height mask)
                device=self.device,
                dtype=torch.bool,
            )
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 高度只依赖 base_pos_height_mask。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask[..., 0] = torch.logical_and(mask[..., 0], self._motion_reference.data.base_pos_height_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 直接读取参考世界坐标 z 值；当前未扣除地形高度。
        self._command[env_ids, :] = self._motion_reference.data.base_pos_w[env_ids][:, :, 2:3]
        self._command[env_ids] *= (
            self._motion_reference.data.base_pos_height_mask[env_ids].unsqueeze(-1)
            * self._motion_reference.data.validity[env_ids].unsqueeze(-1)
            * self._mask[env_ids]
        )
        if self.cfg.current_state_command:
            self._current_state[env_ids] = (
                self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w[env_ids, 2:3].unsqueeze(1)
            )

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_vis_marker_pos_w"):
            return
        self._visualizer.visualize(
            translations=self._vis_marker_pos_w,
        )

    def _compute_debug_vis_data(self):
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        marker_translation = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w.clone()
        marker_translation[:, 2] = self._command[ALL_INDICES, aiming_frame_idx, 0]
        self._vis_marker_pos_w = marker_translation


class BaseLinVelRefCommand(ShadowingCommandBase):
    """基座线速度参考命令。

    将参考世界系线速度转换到参考 base 坐标系，输出 xyz 三维速度序列。
    """

    cfg: BaseLinVelRefCommandCfg

    def __init__(self, cfg: BaseLinVelRefCommandCfg, env: ManagerBasedRLEnv):
        self.cfg = cfg
        super().__init__(cfg, env)
        # 每帧输出一个 3D base 局部线速度。
        data_dims = (3,)
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, *data_dims),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, 1),  # (velocity mask)
            device=self.device,
            dtype=torch.bool,
        )
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, 1),  # (velocity mask)
                device=self.device,
                dtype=torch.bool,
            )
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 当前 motion reference 未提供单独的速度 mask，因此只使用命令自身 mask。
        mask = self._mask  # No mask from motion reference data currently.
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 把世界系参考速度投影到参考 base 坐标系，降低全局朝向对 policy 的耦合。
        self._command[env_ids] = math_utils.quat_apply_inverse(
            self._motion_reference.data.base_quat_w[env_ids], self._motion_reference.data.base_lin_vel_w[env_ids]
        )
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._mask[env_ids]
        if self.cfg.current_state_command:
            self._current_state[env_ids] = (
                self._env.scene[self.cfg.asset_cfg.name].data.root_lin_vel_b[env_ids].unsqueeze(1)
            )


class JointPosRefCommand(ShadowingCommandBase):
    """关节位置参考命令。

    输出 ``参考关节位置 - 默认关节位置``，即相对默认姿态的关节偏移。
    """

    cfg: JointPosRefCommandCfg

    def __init__(self, cfg: JointPosRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        # 关节维度由 motion reference 数据决定，通常等于机器人受控 DOF 数。
        data_dims = (self._motion_reference.data.joint_pos.shape[2],)
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, *data_dims),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, self._motion_reference.data.joint_pos.shape[2]),
            device=self.device,
            dtype=torch.bool,
        )  # (num_envs, num_frames, num_joints)
        # 缓存默认关节位置，命令输出的是相对默认位置的偏移。
        self._default_joint_pos = self._env.scene[cfg.asset_cfg.name].data.default_joint_pos.clone()
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, self._motion_reference.data.joint_pos.shape[2]),
                device=self.device,
                dtype=torch.bool,
            )  # (num_envs, 1, num_joints)
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 每个关节都有独立 mask，允许参考文件缺少部分关节轨迹。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask = torch.logical_and(mask, self._motion_reference.data.joint_pos_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 参考关节位置转为相对默认姿态的偏移。
        self._command[env_ids, :] = self._motion_reference.data.joint_pos[env_ids] - self._default_joint_pos[
            env_ids
        ].unsqueeze(1)
        self._command[env_ids, :] *= self._motion_reference.data.joint_pos_mask[env_ids]
        self._command[env_ids, :] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1)
        self._command[env_ids, :] *= self._mask[env_ids]
        if self.cfg.current_state_command:
            self._current_state[env_ids] = self._env.scene[self.cfg.asset_cfg.name].data.joint_pos[env_ids].unsqueeze(
                1
            ) - self._default_joint_pos[env_ids].unsqueeze(1)


class JointPosErrRefCommand(ShadowingCommandBase):
    """关节位置误差命令。

    输出 ``参考关节位置 - 当前关节位置``，让 policy 直接看到需要追踪的误差。
    """

    cfg: JointPosErrRefCommandCfg

    def __init__(self, cfg: JointPosErrRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        # 输出维度与关节位置参考一致。
        data_dims = (self._motion_reference.data.joint_pos.shape[2],)
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, *data_dims),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, self._motion_reference.data.joint_pos.shape[2]),
            device=self.device,
            dtype=torch.bool,
        )  # (num_envs, num_frames, num_joints)
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, self._motion_reference.data.joint_pos.shape[2]),
                device=self.device,
                dtype=torch.bool,
            )
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 沿用 joint_pos_mask，只在参考关节有效时输出误差。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask = torch.logical_and(mask, self._motion_reference.data.joint_pos_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 实时误差 = 参考序列 - 当前机器人关节位置。
        self._command[env_ids, :] = self._motion_reference.data.joint_pos[env_ids] - self._env.scene[
            self.cfg.asset_cfg.name
        ].data.joint_pos[env_ids].unsqueeze(1)
        self._command[env_ids] *= (
            self._motion_reference.data.joint_pos_mask[env_ids]
            * self._motion_reference.data.validity[env_ids].unsqueeze(-1)
            * self._mask[env_ids]
        )


class JointVelRefCommand(ShadowingCommandBase):
    """关节速度参考命令。

    输出 ``参考关节速度 - 默认关节速度``，默认速度通常为零。
    """

    cfg: JointVelRefCommandCfg

    def __init__(self, cfg: JointVelRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        # 关节速度维度由 motion reference 数据决定。
        data_dims = (self._motion_reference.data.joint_vel.shape[2],)
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, *data_dims),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, self._motion_reference.data.joint_vel.shape[2]),
            device=self.device,
            dtype=torch.bool,
        )  # (num_envs, num_frames, num_joints)
        # 缓存默认关节速度，命令输出相对默认速度的偏移。
        self._default_joint_vel = self._env.scene[cfg.asset_cfg.name].data.default_joint_vel.clone()
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, self._motion_reference.data.joint_vel.shape[2]),
                device=self.device,
                dtype=torch.bool,
            )  # (num_envs, 1, num_joints)
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 每个关节速度通道都有独立 mask。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask = torch.logical_and(mask, self._motion_reference.data.joint_vel_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 参考速度转为相对默认速度的偏移。
        self._command[env_ids, :] = self._motion_reference.data.joint_vel[env_ids] - self._default_joint_vel[
            env_ids
        ].unsqueeze(1)
        self._command[env_ids, :] *= (
            self._motion_reference.data.joint_vel_mask[env_ids]
            * self._motion_reference.data.validity[env_ids].unsqueeze(-1)
            * self._mask[env_ids]
        )
        if self.cfg.current_state_command:
            self._current_state[env_ids] = self._env.scene[self.cfg.asset_cfg.name].data.joint_vel[env_ids].unsqueeze(
                1
            ) - self._default_joint_vel[env_ids].unsqueeze(1)


class LinkRefCommand(ShadowingCommandBase):
    """关注 link 的完整位姿参考命令。

    输出每个关注 link 在 base 坐标系下的位置与旋转，张量形状为
    ``(num_envs, num_frames, num_links, data_dim)``。
    """

    cfg: LinkRefCommandCfg

    def __init__(self, cfg: LinkRefCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        # 根据 link 旋转编码方式决定每个 link 的数据维度：位置 3 维 + 旋转维度。
        if self.cfg.rotation_mode == "quaternion":
            data_dims = (3 + 4,)
        elif self.cfg.rotation_mode in ["axis_angle", "euler"]:
            data_dims = (3 + 3,)
        elif self.cfg.rotation_mode == "tannorm":
            data_dims = (3 + 6,)
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, self._motion_reference.num_link_to_ref, *data_dims),
            device=self.device,
        )
        self._mask = torch.ones(
            (
                self.num_envs,
                self._motion_reference.num_frames,
                self._motion_reference.num_link_to_ref,
                2,  # (position mask, rotation mask)
            ),
            device=self.device,
            dtype=torch.bool,
        )  # (num_envs, num_frames, num_links, 2) # (position mask, rotation mask)
        self._body_ids = self._env.scene[cfg.asset_cfg.name].find_bodies(
            self._motion_reference.cfg.link_of_interests, preserve_order=True
        )[0]
        # 保存关注 link 的 body id，顺序与 motion reference 中 link_of_interests 保持一致。
        # current_state_command 会把当前 link 状态作为额外一帧。
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, self._motion_reference.num_link_to_ref, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, self._motion_reference.num_link_to_ref, 2),
                device=self.device,
                dtype=torch.bool,
            )  # (num_envs, 1, num_links, 2) # (position mask, rotation mask)
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # link 的位置和旋转分别有独立 mask，便于只跟踪其中一部分。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask[..., 0] = torch.logical_and(mask[..., 0], self._motion_reference.data.link_pos_mask)
        mask[..., 1] = torch.logical_and(mask[..., 1], self._motion_reference.data.link_rot_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 位置参考已由 motion reference 转到 base 坐标系，直接按 mask 写入命令。
        self._command[env_ids, :, :, :3] = (
            self._motion_reference.data.link_pos_b[env_ids]
            * self._motion_reference.data.link_pos_mask[env_ids].unsqueeze(-1)
            * self._mask[env_ids, :, :, 0:1]
        )
        if self.cfg.rotation_mode == "quaternion":
            # 四元数模式直接保存 base 坐标系下的 link 旋转。
            self._command[env_ids, :, :, 3:7] = (
                self._motion_reference.data.link_quat_b[env_ids]
                * self._motion_reference.data.link_rot_mask[env_ids].unsqueeze(-1)
                * self._mask[env_ids, :, :, 1:2]
            )
        elif self.cfg.rotation_mode == "axis_angle":
            # 轴角模式更紧凑，常用于避免四元数单位约束。
            self._command[env_ids, :, :, 3:6] = (
                math_utils.axis_angle_from_quat(
                    self._motion_reference.data.link_quat_b[env_ids],
                )
                * self._motion_reference.data.link_rot_mask[env_ids].unsqueeze(-1)
                * self._mask[env_ids, :, :, 1:2]
            )
        elif self.cfg.rotation_mode == "euler":
            # 欧拉角模式用于兼容部分低维控制输入。
            euler_ = torch.stack(
                math_utils.euler_xyz_from_quat(
                    self._motion_reference.data.link_quat_b[env_ids].reshape(-1, 4),
                ),
                dim=-1,
            )
            self._command[env_ids, :, :, 3:6] = (
                euler_.reshape(-1, self._motion_reference.num_frames, self._motion_reference.num_link_to_ref, 3)
                * self._motion_reference.data.link_rot_mask[env_ids].unsqueeze(-1)
                * self._mask[env_ids, :, :, 1:2]
            )
        elif self.cfg.rotation_mode == "tannorm":
            # tan-norm 用切向量和法向量表示旋转，输出 6 维。
            self._command[env_ids, :, :, 3:9] = (
                instinct_math_utils.quat_to_tan_norm(self._motion_reference.data.link_quat_b[env_ids])
                * self._motion_reference.data.link_rot_mask[env_ids].unsqueeze(-1)
                * self._mask[env_ids, :, :, 1:2]
            )
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1).unsqueeze(-1)

        if self.cfg.current_state_command:
            # 当前 link 位置从世界系转到机器人 base 局部系，与参考命令坐标系对齐。
            root_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w
            root_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w
            root_pos_w_inv, root_quat_w_inv = math_utils.subtract_frame_transforms(
                root_pos_w[env_ids], root_quat_w[env_ids]
            )
            self._current_state[env_ids, :, :, :3] = math_utils.transform_points(
                self._env.scene[self.cfg.asset_cfg.name].data.body_link_pos_w[env_ids][:, self._body_ids],
                root_pos_w_inv,
                root_quat_w_inv,
            ).unsqueeze(1)
            current_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.body_link_quat_w[env_ids][:, self._body_ids]
            current_quat_b = math_utils.quat_mul(
                root_quat_w_inv.unsqueeze(1).expand(-1, self._motion_reference.num_link_to_ref, -1),
                current_quat_w,
            )

            # 当前 link 旋转按配置编码，作为额外状态帧。
            if self.cfg.rotation_mode == "quaternion":
                self._current_state[env_ids, :, :, 3:7] = current_quat_b.unsqueeze(1)
            elif self.cfg.rotation_mode == "axis_angle":
                self._current_state[env_ids, :, :, 3:6] = math_utils.axis_angle_from_quat(current_quat_b).unsqueeze(1)
            elif self.cfg.rotation_mode == "euler":
                self._current_state[env_ids, :, :, 3:6] = torch.stack(
                    math_utils.euler_xyz_from_quat(current_quat_b),
                    dim=1,
                )
            elif self.cfg.rotation_mode == "tannorm":
                self._current_state[env_ids, :, :, 3:9] = instinct_math_utils.quat_to_tan_norm(
                    current_quat_b
                ).unsqueeze(1)

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_vis_link_pos_w"):
            return
        self._visualizer.visualize(
            translations=self._vis_link_pos_w,
            orientations=self._vis_link_quat_w,
        )

    def _compute_debug_vis_data(self):
        root_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w
        root_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w

        # 命令在 base 局部系中定义；marker 可视化需要转换回世界坐标系。
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        keyframe_command = self._command[ALL_INDICES, aiming_frame_idx]
        num_links = keyframe_command.shape[1]
        link_pos_w = math_utils.transform_points(
            keyframe_command[:, :, :3],
            root_pos_w,
            root_quat_w,
        )
        if self.cfg.rotation_mode == "quaternion":
            link_quat_w = math_utils.quat_mul(
                root_quat_w.unsqueeze(1).expand(-1, num_links, -1),
                keyframe_command[:, :, 3:7],
            )
        elif self.cfg.rotation_mode == "axis_angle":
            link_rot_b = keyframe_command[:, :, 3:6].reshape(-1, 3)
            link_quat_b = math_utils.quat_from_angle_axis(torch.norm(link_rot_b, dim=-1), link_rot_b)
            link_quat_w = math_utils.quat_mul(
                root_quat_w.unsqueeze(1).expand(-1, num_links, -1),
                link_quat_b.reshape(-1, num_links, 4),
            )
        elif self.cfg.rotation_mode == "euler":
            link_rot_b = keyframe_command[:, :, 3:6].reshape(-1, 3)
            link_quat_b = math_utils.quat_from_euler_xyz(
                link_rot_b[..., 0],  # pitch
                link_rot_b[..., 1],  # roll
                link_rot_b[..., 2],  # yaw
            )
            link_quat_w = math_utils.quat_mul(
                root_quat_w.unsqueeze(1).expand(-1, num_links, -1),
                link_quat_b.reshape(-1, num_links, 4),
            )
        elif self.cfg.rotation_mode == "tannorm":
            link_rot_b = keyframe_command[:, :, 3:9].reshape(-1, 6)
            link_quat_b = instinct_math_utils.tan_norm_to_quat(link_rot_b)
            link_quat_w = math_utils.quat_mul(
                root_quat_w.unsqueeze(1).expand(-1, num_links, -1),
                link_quat_b.reshape(-1, num_links, 4),
            )
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")

        self._vis_link_pos_w = link_pos_w.reshape(-1, 3)
        self._vis_link_quat_w = link_quat_w.reshape(-1, 4)


class LinkPosRefCommand(ShadowingCommandBase):
    """关注 link 的位置参考命令。

    只输出每个关注 link 在 base 坐标系下的位置。
    """

    cfg: LinkPosRefCommandCfg

    def __init__(self, cfg: LinkPosRefCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # 每个 link 的位置参考固定为 xyz 三维。
        data_dims = (3,)
        self._command = torch.zeros(
            (self.num_envs, self._motion_reference.num_frames, self._motion_reference.num_link_to_ref, *data_dims),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, self._motion_reference.num_link_to_ref),
            device=self.device,
            dtype=torch.bool,
        )  # (num_envs, num_frames, num_links) # (position mask)
        self._body_ids = self._env.scene[cfg.asset_cfg.name].find_bodies(
            self._motion_reference.cfg.link_of_interests, preserve_order=True
        )[0]
        # 缓存关注 link 的 body id，用于读取机器人当前 link 位置。
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, self._motion_reference.num_link_to_ref, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, self._motion_reference.num_link_to_ref),
                device=self.device,
                dtype=torch.bool,
            )  # (num_envs, 1, num_links, 1) # (position mask)
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 位置命令只依赖 link_pos_mask。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask = torch.logical_and(mask, self._motion_reference.data.link_pos_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 参考 link_pos_b 已经是 base 局部系位置。
        self._command[env_ids, :, :, :] = (
            self._motion_reference.data.link_pos_b[env_ids]
            * self._motion_reference.data.link_pos_mask[env_ids].unsqueeze(-1)
            * self._motion_reference.data.validity[env_ids].unsqueeze(-1).unsqueeze(-1)
            * self._mask[env_ids].unsqueeze(-1)
        )

        if self.cfg.current_state_command:
            # 额外当前状态帧需要把当前世界系 link 位置变到 base 局部系。
            root_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w[env_ids]
            root_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids]
            root_pos_w_inv, root_quat_w_inv = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w)
            self._current_state[env_ids] = math_utils.transform_points(
                self._env.scene[self.cfg.asset_cfg.name].data.body_pos_w[env_ids][:, self._body_ids],
                root_pos_w_inv,
                root_quat_w_inv,
            ).unsqueeze(1)

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_vis_link_pos_w"):
            return
        self._visualizer.visualize(
            translations=self._vis_link_pos_w,
        )

    def _compute_debug_vis_data(self):
        root_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w
        root_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w

        # 调试 marker 需要世界系位置。
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        keyframe_command = self._command[ALL_INDICES, aiming_frame_idx]
        link_pos_w = math_utils.transform_points(
            keyframe_command[:, :, :3],
            root_pos_w,
            root_quat_w,
        )
        self._vis_link_pos_w = link_pos_w.reshape(-1, 3)


class LinkRotRefCommand(ShadowingCommandBase):
    """关注 link 的旋转参考命令。

    只输出每个关注 link 在 base 坐标系下的旋转。
    """

    cfg: LinkRotRefCommandCfg

    def __init__(self, cfg: LinkRotRefCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # 根据 rotation_mode 决定每个 link 的旋转输出维度。
        if self.cfg.rotation_mode == "quaternion":
            data_dims = (4,)
        elif self.cfg.rotation_mode in ["axis_angle", "euler"]:
            data_dims = (3,)
        elif self.cfg.rotation_mode == "tannorm":
            data_dims = (6,)
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")
        self._command = torch.zeros(
            (self.num_envs, self._motion_reference.num_frames, self._motion_reference.num_link_to_ref, *data_dims),
            device=self.device,
        )
        self._mask = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, self._motion_reference.num_link_to_ref),
            device=self.device,
            dtype=torch.bool,
        )  # (num_envs, num_frames, num_links, 1) # (rotation mask)
        self._body_ids = self._env.scene[cfg.asset_cfg.name].find_bodies(
            self._motion_reference.cfg.link_of_interests, preserve_order=True
        )[0]
        # 缓存关注 link 的 body id，用于读取当前 link 旋转。
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, self._motion_reference.num_link_to_ref, *data_dims),
                device=self.device,
            )
            self._current_state_mask = torch.ones(
                (self.num_envs, 1, self._motion_reference.num_link_to_ref),
                device=self.device,
                dtype=torch.bool,
            )  # (num_envs, 1, num_links, 1) # (rotation mask)
        self._update_command()

    @property
    def mask(self) -> torch.Tensor:
        # 旋转命令只依赖 link_rot_mask。
        mask = torch.logical_and(
            self._mask,
            self._motion_reference.data.validity.unsqueeze(-1),
        )
        mask = torch.logical_and(mask, self._motion_reference.data.link_rot_mask)
        if self.cfg.current_state_command:
            return torch.cat([mask, self._current_state_mask], dim=1)
        return mask

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # motion reference 已提供 base 坐标系下的 link 四元数。
        link_quat_ref_b = self._motion_reference.data.link_quat_b[env_ids]
        # 根据配置把四元数参考编码成对应输出格式。
        if self.cfg.rotation_mode == "quaternion":
            self._command[env_ids] = link_quat_ref_b
        elif self.cfg.rotation_mode == "axis_angle":
            self._command[env_ids] = math_utils.axis_angle_from_quat(link_quat_ref_b)
        elif self.cfg.rotation_mode == "euler":
            link_quat_ref_b_ = link_quat_ref_b.reshape(-1, 4)
            self._command[env_ids] = torch.stack(
                math_utils.euler_xyz_from_quat(link_quat_ref_b_),
                dim=-1,
            ).reshape(-1, self._motion_reference.num_frames, self._motion_reference.num_link_to_ref, 3)
        elif self.cfg.rotation_mode == "tannorm":
            self._command[env_ids] = instinct_math_utils.quat_to_tan_norm(link_quat_ref_b)
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")
        self._command[env_ids] *= self._motion_reference.data.link_rot_mask[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1).unsqueeze(-1)
        self._command[env_ids] *= self._mask[env_ids].unsqueeze(-1)

        if self.cfg.current_state_command:
            # 额外当前状态帧读取当前 link 世界系旋转，并转换到 base 相关表示。
            current_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.body_quat_w[env_ids]
            current_quat_w = current_quat_w[:, self._body_ids]
            current_quat_b = math_utils.quat_mul(
                self._env.scene[self.cfg.asset_cfg.name]
                .data.root_quat_w[env_ids]
                .unsqueeze(1)
                .expand(-1, self._motion_reference.num_link_to_ref, -1),
                current_quat_w,
            )
            if self.cfg.rotation_mode == "quaternion":
                self._current_state[env_ids, 0] = current_quat_b
            elif self.cfg.rotation_mode == "axis_angle":
                self._current_state[env_ids, 0] = math_utils.axis_angle_from_quat(current_quat_b)
            elif self.cfg.rotation_mode == "euler":
                self._current_state[env_ids, 0] = math_utils.euler_xyz_from_quat(current_quat_b)
            elif self.cfg.rotation_mode == "tannorm":
                self._current_state[env_ids, 0] = instinct_math_utils.quat_to_tan_norm(current_quat_b)


class LinkPosErrRefCommand(LinkPosRefCommand):
    """关注 link 的位置误差命令。

    输出 ``参考 link_pos_b - 当前 link_pos_b``，直接给出 base 局部系下的位移误差。
    """

    cfg: LinkPosErrRefCommandCfg

    def __init__(self, cfg: LinkPosErrRefCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 先把当前 link 世界系位置变换到当前机器人 base 局部系。
        link_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.body_pos_w[:, self._body_ids]
        root_pos_w_inv, root_quat_w_inv = math_utils.subtract_frame_transforms(
            self._env.scene[self.cfg.asset_cfg.name].data.root_pos_w[env_ids],
            self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids],
        )
        link_pos_b = math_utils.transform_points(
            link_pos_w[env_ids],
            root_pos_w_inv,
            root_quat_w_inv,
        )
        # 与参考 base 局部系 link 位置相减，得到每个未来帧的误差向量。
        self._command[env_ids] = self._motion_reference.data.link_pos_b[env_ids] - link_pos_b.unsqueeze(1)
        self._command[env_ids] *= self._motion_reference.data.link_pos_mask[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1).unsqueeze(-1)
        self._command[env_ids] *= self._mask[env_ids].unsqueeze(-1)

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_vis_err_pos"):
            return
        # 用箭头显示 link 位置误差方向和大小。
        self._visualizer.visualize(
            translations=self._vis_err_pos,
            orientations=self._vis_err_quat,
            scales=self._vis_err_scale,
        )

    def _compute_debug_vis_data(self):
        root_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w
        link_pos_w = self._env.scene[self.cfg.asset_cfg.name].data.body_pos_w[:, self._body_ids]

        # 误差命令是 base 局部系向量，可视化前转到世界系。
        aiming_frame_idx = self._motion_reference.aiming_frame_idx
        ALL_INDICES = self._motion_reference.ALL_INDICES
        keyframe_command = self._command[ALL_INDICES, aiming_frame_idx]  # (n_envs, n_links, 3)
        num_links = keyframe_command.shape[1]
        link_pos_err_w = math_utils.quat_apply(
            root_quat_w.unsqueeze(1).expand(-1, num_links, -1),
            keyframe_command,
        ).reshape(-1, 3)
        err_scale, err_quat, err_pos = self._resolve_direction_to_arrow(link_pos_err_w, link_pos_w.reshape(-1, 3))

        self._vis_err_pos = err_pos
        self._vis_err_quat = err_quat
        self._vis_err_scale = err_scale

    def _resolve_direction_to_arrow(
        self,
        direction: torch.Tensor,
        start_point: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """根据误差向量计算箭头 marker 的姿态、尺度和位置。

        Args:
            direction: The direction of the arrow in shape (N, 3).
            start_point: The starting point of the arrow in shape (N, 3)
        """
        # 以 marker 默认 x 轴为箭头初始方向，然后旋转到误差方向。
        default_scale = self._visualizer.cfg.markers["arrow"].scale
        default_direction = torch.zeros_like(direction)
        default_direction[:, 0] = 1.0
        normalized_direction = direction / torch.norm(direction, dim=-1, keepdim=True)
        # 箭头长度随误差范数缩放，便于直观看出误差大小。
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(direction.shape[0], 1)
        arrow_scale[:, 0] *= torch.norm(direction, dim=-1) * 10
        # 计算从默认 x 轴旋转到目标方向的轴角，再转为四元数。
        axis = torch.cross(default_direction, normalized_direction, dim=-1)
        dot_prod_ = torch.sum(default_direction * normalized_direction, dim=-1)
        angle = torch.acos(torch.clamp(dot_prod_, -1.0, 1.0))
        arrow_quat = math_utils.quat_from_angle_axis(
            angle,
            axis,
        )
        # NOTE: arrow USD 的原点不在起点也不在中心，而在箭头长度 25% 处。
        arrow_pos = start_point + 0.25 * direction

        return arrow_scale, arrow_quat, arrow_pos


class LinkRotErrRefCommand(LinkRotRefCommand):
    """关注 link 的旋转误差命令。

    输出从当前 link 旋转到参考 link 旋转的相对旋转，可在 base 系或世界系计算。
    """

    cfg: LinkRotErrRefCommandCfg

    def __init__(self, cfg: LinkRotErrRefCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # 读取当前 link 世界系旋转，并筛选关注 link。
        link_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.body_quat_w[env_ids]
        link_quat_w = link_quat_w[:, self._body_ids]  # (n_envs, n_links, 4)
        if self.cfg.in_base_frame:
            # 在 base 坐标系下比较当前 link 与参考 link 的旋转。
            root_quat_w = self._env.scene[self.cfg.asset_cfg.name].data.root_quat_w[env_ids]
            link_quat_ref_ = self._motion_reference.data.link_quat_b[env_ids]
            link_quat_ = math_utils.quat_mul(
                math_utils.quat_inv(root_quat_w.unsqueeze(1).expand(-1, self._motion_reference.num_link_to_ref, -1)),
                link_quat_w,
            )
        else:
            # 在世界坐标系下比较当前 link 与参考 link 的旋转。
            link_quat_ref_ = self._motion_reference.data.link_quat_w[env_ids]
            link_quat_ = link_quat_w
        # 误差四元数表示“从当前 link 姿态旋转到参考 link 姿态”的相对旋转。
        link_quat_err = math_utils.quat_mul(
            math_utils.quat_inv(link_quat_).unsqueeze(1).expand(-1, self._motion_reference.num_frames, -1, -1),
            link_quat_ref_,
        )
        if self.cfg.rotation_mode == "quaternion":
            self._command[env_ids] = link_quat_err
        elif self.cfg.rotation_mode == "axis_angle":
            self._command[env_ids] = math_utils.axis_angle_from_quat(link_quat_err)
        elif self.cfg.rotation_mode == "euler":
            link_quat_err_ = link_quat_err.reshape(-1, 4)
            self._command[env_ids] = torch.stack(
                math_utils.euler_xyz_from_quat(link_quat_err_),
                dim=-1,
            ).reshape(-1, self._motion_reference.num_frames, self._motion_reference.num_link_to_ref, 3)
            # (n_envs, n_frames, n_links, 3)
            # euler angles in xyz order
            # (pitch, roll, yaw)
        elif self.cfg.rotation_mode == "tannorm":
            self._command[env_ids] = instinct_math_utils.quat_to_tan_norm(link_quat_err)
        else:
            raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")
        self._command[env_ids] *= self._motion_reference.data.link_rot_mask[env_ids].unsqueeze(-1)
        self._command[env_ids] *= self._motion_reference.data.validity[env_ids].unsqueeze(-1).unsqueeze(-1)
        self._command[env_ids] *= self._mask[env_ids].unsqueeze(-1)

        if self.cfg.current_state_command:
            # 当前状态帧表示零误差；不同旋转编码下填入对应的单位旋转。
            self._current_state[env_ids] = 0.0
            if self.cfg.rotation_mode == "quaternion":
                self._current_state[env_ids, :, :, -1] = 1
            elif self.cfg.rotation_mode in ("axis_angle", "euler"):
                pass  # already set to zero
            elif self.cfg.rotation_mode == "tannorm":
                self._current_state[env_ids, :, :, 0] = 1
                self._current_state[env_ids, :, :, 5] = 1
            else:
                raise ValueError(f"Invalid rotation mode: {self.cfg.rotation_mode}")


class TimeToTargetCommand(ShadowingCommandBase):
    """到目标帧剩余时间命令。

    输出每个参考帧距离当前时刻的剩余秒数；无效值由 motion reference 侧控制。
    """

    cfg: TimeToTargetCommandCfg

    def __init__(self, cfg: TimeToTargetCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term class.

        ## NOTE
            There is no mask for this command. The invalid value should be set to -1.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        # 初始化基础命令项；该命令没有独立 mask，无效时间通常设为 -1。
        super().__init__(cfg, env)
        # generate the command tensor buffer
        data_dims = (1,)
        self._command = torch.ones(
            (self.num_envs, self._motion_reference.num_frames, *data_dims),
            device=self.device,
        )
        # generate state buffer in case we need additional frame as a pseudo command frame
        if self.cfg.current_state_command:
            self._current_state = torch.zeros(
                (self.num_envs, 1, *data_dims),
                device=self.device,
            )
        self._update_command()

    def _update_command_by_env_ids(self, env_ids: Sequence[int] | torch.Tensor):
        # motion reference 给出刷新时刻的剩余时间；减去已流逝时间得到实时剩余时间。
        self._command[env_ids, :, 0] = self._motion_reference.data.time_to_target_frame[
            env_ids
        ] - self._motion_reference.time_passed_from_update[env_ids].unsqueeze(-1)
