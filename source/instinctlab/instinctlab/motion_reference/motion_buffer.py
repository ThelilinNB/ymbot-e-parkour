from __future__ import annotations

import os
import yaml
from collections.abc import Sequence
from copy import copy
from typing import TYPE_CHECKING, Callable

import omni.log as omni_log
import omni.physics.tensors.impl.api as physx

import isaaclab.utils.math as math_utils

from .motion_reference_data import MotionReferenceData, MotionReferenceState

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene
    from .motion_reference_cfg import MotionBufferCfg

import torch


class MotionBuffer:
    """运动数据缓冲区基类。

    它的角色类似 PyTorch Dataset：给定 env_ids 和采样时间，往
    ``MotionReferenceData`` 中填充对应环境的参考运动。不同子类可以来自离线
    文件，也可以在线生成动作（generative=True）。
    """

    # False 表示默认是“离线数据缓冲区”；生成式 buffer 子类可以改为 True。
    generative: bool = False

    def __init__(
        self,
        cfg: MotionBufferCfg,
        articulation_view: physx.ArticulationView,
        link_of_interests: Sequence[str],
        forward_kinematics_func: Callable[..., torch.Tensor],
        device: torch.device,
    ) -> None:
        # 保存配置对象，子类会读取其中的数据路径、采样策略等参数。
        self.cfg = cfg
        # PhysX articulation view，用于读取 robot DOF 限制、body 信息等。
        self.articulation_view = articulation_view
        """访问机器人 articulation 状态的 PhysX view，例如 root pose、关节限制等。"""
        # 需要在参考数据中额外计算/返回的关键 link 名称。
        self.link_of_interests = link_of_interests
        # manager 预先构建好的 FK 函数，buffer 用它从关节角推导关注 link 位姿。
        self.forward_kinematics_func = forward_kinematics_func
        """预构建的正运动学函数，用于计算关注 link 的位姿。

        - input: joint_pos [N, num_joints],
        - output: link_poses [N, num_links, 7].
        """
        # 数据所在设备，通常是 cuda。
        self.device = device

        # 读取机器人 DOF 限制，去掉 env 维度后缓存到 buffer 设备上。
        _joint_limits = self.articulation_view.get_dof_limits()[0]  # remove the env dimension
        self._joint_limits = _joint_limits.to(self.device)

    """
    Properties.
    """

    @property
    def num_trajectories(self) -> int:
        """该 buffer 中可采样轨迹数量。

        离线文件通常是真实轨迹条数；生成式 buffer 可以返回一个虚拟数量。
        """
        raise NotImplementedError

    @property
    def num_link_to_ref(self) -> int:
        """参考数据中关注 link 的数量。"""
        return len(self.link_of_interests)

    @property
    def num_assigned_envs(self) -> int:
        """分配给当前 buffer 负责填充的环境数量。"""
        return self.assigned_env_slice.stop - self.assigned_env_slice.start

    @property
    def complete_motion_lengths(self) -> torch.Tensor:
        """每个已分配环境对应完整参考运动的长度，单位秒。

        ## NOTE:
        This is typically the length of the motion reference data, which does not depend on the starting time of the env.
        """
        # 基类占位：默认无限长，表示不会因为动作长度耗尽而终止。
        return torch.ones(self.num_assigned_envs, device=self.device) * torch.inf

    @property
    def assigned_motion_lengths(self) -> torch.Tensor:
        """从当前 episode 起始时间算起，剩余可用参考运动长度，单位秒。

        ## NOTE:
        This is the time length from the starting time of the env to the end of the motion reference data.
        It should be shorter than `self.complete_motion_lengths` if the env starts at a later time.
        """
        # 基类没有起始时间概念，直接返回完整长度。
        return self.complete_motion_lengths

    """
    Operations for startup.
    """

    def enable_trajectories(self, traj_ids: torch.Tensor | slice | None = None) -> None:
        """启用当前进程/当前 buffer 可采样的轨迹子集。

        Assuming all motion reference trajectories are stored in a sequential way, the motion manager will call this
        function to enable only the selected trajectories, depending on how multi-processing is implemented.
        By "enabled", it means the motion buffer will generate the motion data for only the enabled trajectories.
        ## Args:
            - traj_ids: The trajectory IDs to enable. start from 0 to `self.num_trajectories - 1` in this motion buffer.
                If None, enable all trajectories.
                If values are out of range, just ignore them. (In other words, no motion enabled if all traj_ids are out of range.)
        """
        # 基类不做任何筛选；离线数据子类会覆盖该函数。
        pass

    def set_env_ids_assignments(self, env_ids: slice) -> None:
        """设置当前 buffer 负责的全局 env_id 连续区间。

        MotionReferenceManager 会把所有环境分配给不同 buffer；buffer 只应该填充
        自己负责的 env slice。

        NOTE: Currently only support continuous env IDs. (for simplicity)
        """
        # 目前要求 env_ids 是连续 slice，便于 env_ids 与 assigned_ids 做简单减法映射。
        assert env_ids.step is None, "Currently only support continuous env IDs."
        self.assigned_env_slice = env_ids

    """
    Operations for rollouts. (motion update and reset)
    """

    def reset(
        self, env_ids: Sequence[int] | torch.Tensor | None, symmetric_augmentation_mask_buffer: torch.Tensor
    ) -> None:
        """重置指定环境在该 buffer 内的采样状态。

        ## Args:
            - env_ids: The environment IDs to reset the motion buffer, which is among the entire num_envs.
                If None, reset all buffers.
            - symmetric_augmentation_mask_buffer: The buffer to store the symmetric augmentation mask for each env. The
                motion buffer is expected to sample and fill the symmetric augmentation mask for each env. Because some
                of the motions do or do not support symmetric augmentation.
                NOTE: the motion buffer is not responsible for the symmetric augmentation, but only to update the mask for now.
        """
        raise NotImplementedError

    def fill_init_reference_state(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        env_origins: torch.Tensor,
        state_buffer: MotionReferenceState,
    ) -> None:
        """填充指定环境 reset 时使用的初始参考状态。

        reset 事件会读取 ``MotionReferenceState``，把机器人 root pose、root velocity
        和 joint state 写入仿真。

        ## Args:
            - env_ids: The environment IDs to fill the initial reference state.
            - env_origins: The origins for each robot/env, which is also affecting the motion reference data, shape (num_envs, 3).
            - state_buffer: The MotionReferenceState to fill the initial reference state, which is a buffer for all envs,
                shape (num_envs, ...)
        """
        raise NotImplementedError

    def fill_motion_data(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        sample_timestamp: torch.Tensor,
        env_origins: torch.Tensor,
        data_buffer: MotionReferenceData,
    ) -> None:
        """向 ``MotionReferenceData`` 填充指定环境、指定采样时间的参考序列。

        Fill the motion data to the MotionReferenceData (buffer), but only for the specified env_ids. The motion_buffer
        should not modify any other data in the MotionReferenceData.
        ## NOTE:
            'time_to_target_frame' are not filled.
            num_env_ids is the length of env_ids, which is the number of envs to deal with in this motion buffer.
            num_envs is the total of envs (robots) during the simulation.
        ## Args:
            - env_ids: The environment IDs to fill the motion data.
            - sample_timestamp: The time (s) to sample from the start of each env, shape (num_env_ids, num_frames).
            - env_origins: The origins for each robot/env, which is also affecting the motion reference data, shape (num_envs, 3).
            - data_buffer: The MotionReferenceData to fill the motion data, which is a buffer for all envs,
                shape (num_envs, num_frames, ...)
        """
        raise NotImplementedError

    """
    Helper functions.
    """

    def env_ids_to_assigned_ids(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> torch.Tensor:
        """把全局 env_ids 映射到当前 buffer 内部的局部 assigned_ids。

        Since the motion buffer only fills the motion reference data for the assigned envs, this function maps the
        env_ids to the assigned_ids. env_ids is the selection among all envs, while assigned_ids is the selection among
        the envs assigned to this motion buffer.
        NOTE: Currently only support continuous assigned env IDs. (for simplicity)
        """
        if env_ids is None:
            # None 表示当前 buffer 负责的所有环境，局部编号从 0 到 num_assigned_envs-1。
            return torch.arange(self.num_assigned_envs, device=self.device)
        else:
            # 当前只支持连续 env slice，因此局部 id = 全局 id - slice 起点。
            return env_ids - self.assigned_env_slice.start

    def env_ids_is_assigned(self, env_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        """判断给定全局 env_ids 是否属于当前 buffer 负责的 env slice。"""
        return (env_ids >= self.assigned_env_slice.start) & (env_ids < self.assigned_env_slice.stop)

    def get_current_motion_identifiers(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> list[str]:
        """获取指定环境当前采样 motion 的唯一标识。

        Get the motion identifiers for the specified env_ids. The identifier must be unique for each motion reference
        even between different experiment runs. Typically, the identifier is the motion file path or name.
        If the motion buffer is generative, the identifier should be a motion_buffer-specific parameter combination.
        """
        raise NotImplementedError

    def get_current_motion_weights(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> torch.Tensor:
        """获取指定环境当前 motion 的采样权重。

        Get the current motion weights for the specified env_ids. The motion weights are used to determine the
        probability of selecting a motion reference for each env.
        If the motion buffer is generative, the weights should be based on the current state of the motion buffer.
        """
        return (
            # 默认所有 motion 权重为 1；自适应采样子类可覆盖。
            torch.ones(len(env_ids), device=self.device, dtype=torch.float32)
            if env_ids is not None
            else torch.ones(self.num_assigned_envs, device=self.device, dtype=torch.float32)
        )

    def update_motion_weights(
        self,
        env_ids: torch.Tensor | None = None,
        weight_ratio: float | torch.Tensor = 1.0,
    ) -> None:
        """更新 motion 采样权重。

        Update the motion weights for the motion buffer. This is typically used to update the motion weights based on
        the success or failure of the envs.
        ## Args:
            - env_ids: The environment IDs that should be updated. If None, update all envs.
        """
        pass  # Nothing happens by default, but can be overridden by subclasses.

    def match_scene(self, scene: InteractiveScene):
        """让 motion buffer 根据场景信息做一次匹配/预处理。

        Let the motion buffer match the scene.
        For example a scene-interactive motion may need to match the motion starting point to the terrain.
        Recommended to call `scene.terrain.terrain_origins` and `scene.terrain.subterrain_specific_cfgs`
        to get some structured terrain information.
        """
        pass
