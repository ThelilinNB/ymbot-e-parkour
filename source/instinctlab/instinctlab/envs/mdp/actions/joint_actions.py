"""
自定义关节动作模块。
提供 ActionOverridenMixin 混入类，可将指定维度的动作强制覆盖为固定值，
用于锁定某些关节（如手臂/腰部）以聚焦腿部运动的训练。
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.log

import isaaclab.utils.string as string_utils
from isaaclab.envs.mdp import JointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ActionTerm, ActionTermCfg

    from . import action_cfg


class ActionOverridenMixin:
    """动作覆盖混入类。

    将指定维度的动作输出强制覆盖为预设的固定值。
    通常用于训练时锁定部分关节（如手臂、腰部），
    使 policy 只控制腿部关节，减少动作空间复杂度。
    """

    def __init__(self: ActionTerm, cfg: ActionTermCfg, env: ManagerBasedEnv) -> None:
        """初始化动作覆盖混入。

        Args:
            cfg: 动作项配置，需包含 asset_cfg（关节名）和 override_value（覆盖值）。
            env: 基于管理器的 RL 环境。
        """
        # 调用父类（JointPositionAction）的初始化方法
        super().__init__(cfg, env)  # type: ignore
        # 查找需要被覆盖的关节索引
        self._override_action_ids = self._env.scene[cfg.asset_cfg.name].find_joints(cfg.asset_cfg.joint_names)[0]
        # 保存覆盖值
        self._override_value = cfg.override_value

    def process_actions(self: ActionTerm, action: torch.Tensor):
        """处理动作：将指定维度替换为固定值，其余维度正常处理。

        Args:
            action: 原始动作张量，shape=(num_envs, action_dim)。
        """
        _raw_actions = action  # 保存原始动作（用于后续记录）
        action = _raw_actions.clone()
        # 将覆盖关节的动作值替换为固定值
        action[:, self._override_action_ids] = self._override_value
        super().process_actions(action)
        # 恢复 _raw_actions，保持 action_manager 的记录一致性
        self._raw_actions[:] = _raw_actions


class ActionOverridenJointPositionAction(ActionOverridenMixin, JointPositionAction):
    """带动作覆盖的延迟关节位置动作项。

    在 JointPositionAction 基础上混入 ActionOverridenMixin，
    将指定关节的动作强制设为固定值。
    """

    cfg: action_cfg.ActionOverridenJointPositionActionCfg

