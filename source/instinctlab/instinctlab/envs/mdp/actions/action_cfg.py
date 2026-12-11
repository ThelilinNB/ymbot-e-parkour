"""
自定义动作配置模块。
定义 ActionOverridenJointPositionActionCfg，继承自 JointPositionActionCfg，
配合 ActionOverridenJointPositionAction 使用，将指定关节锁定为固定角度。
"""

from dataclasses import MISSING  # 标记必填字段

from isaaclab.envs.mdp import JointPositionActionCfg
from isaaclab.managers import ActionTerm, SceneEntityCfg
from isaaclab.utils import configclass

from . import joint_actions


@configclass
class ActionOverridenJointPositionActionCfg(JointPositionActionCfg):
    """带动作覆盖的关节位置动作配置类。

    在 JointPositionActionCfg 基础上新增了 asset_cfg 和 override_value 字段，
    用于指定哪些关节需要被覆盖以及覆盖的目标值。
    """

    # 绑定实际执行此配置的动作类
    class_type: type[ActionTerm] = joint_actions.ActionOverridenJointPositionAction

    asset_cfg: SceneEntityCfg = MISSING
    """资产配置，通过 joint_names 指定需要覆盖的关节。此字段为必填。"""

    override_value: float = 0.0
    """将指定关节的动作强制覆盖为此值（单位：弧度）。默认为 0.0（关节保持默认姿态）。"""

