from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, List, Literal

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg, SceneEntityCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, FRAME_MARKER_CFG, RED_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from .shadowing_command import (
    BaseHeightRefCommand,
    BaseLinVelRefCommand,
    HeadingErrorRefCommand,
    HeadingRefCommand,
    JointPosErrRefCommand,
    JointPosRefCommand,
    JointVelRefCommand,
    LinkPosErrRefCommand,
    LinkPosRefCommand,
    LinkRefCommand,
    LinkRotErrRefCommand,
    LinkRotRefCommand,
    PoseRefCommand,
    PositionRefCommand,
    ProjectedGravityRefCommand,
    RotationRefCommand,
    ShadowingCommandBase,
    TimeToTargetCommand,
)


@configclass
class ShadowingCommandBaseCfg(CommandTermCfg):
    """运动跟随命令的通用配置基类。

    所有 shadowing command 都依赖同一个 motion reference，并可选择是否把
    机器人当前状态作为额外一帧拼到命令序列末尾。
    """

    class_type: type = ShadowingCommandBase

    motion_reference: SceneEntityCfg = SceneEntityCfg("motion_reference")
    """用于在 scene 中访问 MotionReferenceManager 的配置。"""

    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    """用于在 scene 中访问机器人资产及其实时状态的配置。"""

    resampling_time_range: List[float] = [1e4, 1e5]
    """IsaacLab CommandTerm 需要的重采样时间范围；本类命令实际由 motion reference 驱动。"""

    current_state_command: bool = False
    """是否把机器人当前状态加入命令空间。

    若为 True，命令序列会比 motion reference 多 1 帧，通常作为 policy 的
    对照帧或自状态输入。
    """


@configclass
class PoseRefCommandCfg(ShadowingCommandBaseCfg):
    """基座位姿参考命令配置，输出位置与旋转组成的序列。"""

    class_type: type = PoseRefCommand

    anchor_frame: Literal["reference", "robot"] = "robot"
    """局部位姿参考使用的锚定坐标系。

    ``robot`` 表示以当前机器人 base 为局部坐标系；``reference`` 表示以
    参考运动当前帧为局部坐标系。
    """

    rotation_mode: Literal["quaterion", "axis_angle", "euler", "tannorm"] = "axis_angle"
    """旋转部分的编码方式及输出维度。

    n_dims:
        - if rotation_mode is "quaternion", data_dim = 3 + 4
        - if rotation_mode is "axis_angle", data_dim = 3 + 3
        - if rotation_mode is "euler", data_dim = 3 + 3
        - if rotation_mode is "tannorm", data_dim = 3 + 6, where 6 consists of tangent and normal vectors
    """

    realtime_mode: int = 0
    """是否按实时机器人姿态刷新局部参考。

    当参考定义在机器人局部坐标系时，位置/旋转可以随当前状态实时重算。
    旋转也可以只依赖机载 IMU 实时刷新。可选值：
    - 0: No real-time update
    - 1: Real-time update in both position and rotation
    - -1: Real-time update in rotation only
    NOTE: Using 0, 1, -1 for backward compatibility, because int(True) == 1 and int(False) == 0
    """

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/PoseRefCommand",
        markers={
            "pose": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd",
                scale=(0.15, 0.15, 0.15),
            ),
        },
    )


@configclass
class PositionRefCommandCfg(ShadowingCommandBaseCfg):
    """基座位置参考命令配置，只输出 xyz 位置序列。"""

    class_type: type = PositionRefCommand

    anchor_frame: Literal["reference", "robot", "ref_rot_robot_pos", "ref_pos_robot_rot"] = "robot"
    """局部位置参考使用的锚定坐标系。

    除完整使用 ``robot`` 或 ``reference`` 坐标系外，还支持参考位置/机器人
    旋转、机器人位置/参考旋转的混合锚定方式。
    """

    realtime_mode: bool = False
    """是否每步都基于当前机器人状态重新计算局部位置参考。"""

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/PositionRefCommand",
        markers={
            "point": sim_utils.SphereCfg(
                radius=0.04,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 1.0)),
            ),
        },
    )


@configclass
class RotationRefCommandCfg(ShadowingCommandBaseCfg):
    """基座旋转参考命令配置，只输出旋转序列。"""

    class_type: type = RotationRefCommand

    rotation_mode: Literal["quaterion", "axis_angle", "euler", "tannorm"] = "axis_angle"
    """旋转编码方式及输出维度。

    n_dims:
        - if rotation_mode is "quaternion", data_dim = 4
        - if rotation_mode is "axis_angle", data_dim = 3
        - if rotation_mode is "euler", data_dim = 3
        - if rotation_mode is "tannorm", data_dim = 6, where 6 consists of tangent and normal vectors
    """

    in_base_frame: bool = True
    """True 表示输出机器人 base 坐标系下的相对旋转，False 表示输出世界系旋转。"""

    realtime_mode: bool = False
    """当 ``in_base_frame`` 为 True 时，是否实时重算相对旋转。"""

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/RotationRefCommand",
        markers={
            "pose": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd",
                scale=(0.15, 0.15, 0.15),
            ),
        },
    )


@configclass
class ProjectedGravityRefCommandCfg(ShadowingCommandBaseCfg):
    """参考姿态下的重力投影命令配置，用于约束 roll/pitch。"""

    class_type: type = ProjectedGravityRefCommand

    visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/ProjectedGravityRefCommand",
    )


@configclass
class HeadingRefCommandCfg(ShadowingCommandBaseCfg):
    """参考 heading/yaw 命令配置。"""

    class_type: type = HeadingRefCommand

    visualizer_cfg: VisualizationMarkersCfg = RED_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/HeadingRefCommand",
    )


@configclass
class HeadingErrorRefCommandCfg(ShadowingCommandBaseCfg):
    """heading 误差命令配置，输出参考 yaw 与当前机器人 yaw 的差。"""

    class_type: type = HeadingErrorRefCommand

    visualizer_cfg: VisualizationMarkersCfg = RED_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/HeadingRefCommand",
    )

    realtime_mode: bool = True
    """是否实时根据当前机器人 yaw 更新误差命令。"""


@configclass
class BaseHeightRefCommandCfg(ShadowingCommandBaseCfg):
    """基座高度参考命令配置，只输出参考 base 的 z 高度。"""

    class_type: type = BaseHeightRefCommand

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/BaseHeightRefCommand",
        markers={
            "patch": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Shapes/disk.usd",
                scale=(0.4, 0.4, 0.01),
                visual_material=sim_utils.GlassMdlCfg(
                    glass_color=(0.0, 1.0, 0.0),
                    glass_ior=1.3,
                ),
            ),
        },
    )


@configclass
class BaseLinVelRefCommandCfg(ShadowingCommandBaseCfg):
    class_type: type = BaseLinVelRefCommand
    """基座线速度参考命令配置，速度会转换到参考 base 坐标系。"""


@configclass
class JointPosRefCommandCfg(ShadowingCommandBaseCfg):
    class_type: type = JointPosRefCommand
    """关节位置参考命令配置，输出相对默认关节位置的偏移。"""


@configclass
class JointPosErrRefCommandCfg(ShadowingCommandBaseCfg):
    """关节位置误差命令配置，输出参考关节位置与当前关节位置的差。"""

    class_type: type = JointPosErrRefCommand

    realtime_mode: bool = False
    """是否实时根据当前关节位置更新误差命令。"""


@configclass
class JointVelRefCommandCfg(ShadowingCommandBaseCfg):
    """关节速度参考命令配置，输出相对默认关节速度的偏移。"""

    class_type: type = JointVelRefCommand


@configclass
class LinkRefCommandCfg(ShadowingCommandBaseCfg):
    """关注 link 的完整位姿参考命令配置。"""

    class_type: type = LinkRefCommand

    rotation_mode: Literal["quaterion", "axis_angle", "euler", "tannorm"] = "axis_angle"
    """link 旋转编码方式及输出维度。

    NOTE: link of interests are specified in MotionReferenceManagerCfg
    n_dims = (
      n_links,
      data_dim,
    )
      - n_links: the number of links to track
      - data_dim: the number of dimensions for each link
        - if rotation_mode is "quaternion", data_dim = 3 + 4
        - if rotation_mode is "axis_angle", data_dim = 3 + 3
        - if rotation_mode is "euler", data_dim = 3 + 3
        - if rotation_mode is "tannorm", data_dim = 3 + 6, where 6 consists of tangent and normal vectors
    """

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/LinkRefCommand",
        markers={
            "point": sim_utils.SphereCfg(
                radius=0.04,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            ),
        },
    )


@configclass
class LinkPosRefCommandCfg(LinkRefCommandCfg):
    """关注 link 的局部位置参考命令配置。"""

    class_type: type = LinkPosRefCommand

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/LinkPosRefCommand",
        markers={
            "point": sim_utils.SphereCfg(
                radius=0.04,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            ),
        },
    )


@configclass
class LinkRotRefCommandCfg(LinkRefCommandCfg):
    """关注 link 的局部旋转参考命令配置。"""

    class_type: type = LinkRotRefCommand

    visualizer_cfg: VisualizationMarkersCfg = None


@configclass
class LinkPosErrRefCommandCfg(LinkRefCommandCfg):
    """关注 link 的位置误差命令配置。"""

    class_type: type = LinkPosErrRefCommand

    realtime_mode: bool = False
    """是否实时根据当前 link 位置更新误差；误差始终在机器人局部坐标系表达。"""

    # in_base_frame: bool = True
    # """ Whether to compute the error in the robot base frame or in the world frame.
    # If True, the reference and state will be link_pos_b
    # If False, the reference and state will be link_pos_w
    # """
    # TODO: Currently, not implemented.

    visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/LinkPosErrRefCommand",
    )


@configclass
class LinkRotErrRefCommandCfg(LinkRefCommandCfg):
    """关注 link 的旋转误差命令配置。"""

    class_type: type = LinkRotErrRefCommand

    realtime_mode: bool = False
    """是否实时根据当前 link 旋转更新误差命令。"""

    in_base_frame: bool = True
    """旋转误差的计算坐标系。

    Whether to compute the error in the robot base frame or in the world frame.
    If True, the reference and state will be link_rot_b
    If False, the reference and state will be link_rot_w
    """

    visualizer_cfg: VisualizationMarkersCfg = None


@configclass
class TimeToTargetCommandCfg(ShadowingCommandBaseCfg):
    """到目标帧剩余时间命令配置。"""

    class_type: type = TimeToTargetCommand

    realtime_mode: bool = False
    """是否实时递减到目标帧的剩余时间。

    In real-time mode, the time-to-target will always be the time currently to the target frame.
    In non-real-time mode, the time-to-target will be the time to the target frame at the time of motion reference refresh.
    """
