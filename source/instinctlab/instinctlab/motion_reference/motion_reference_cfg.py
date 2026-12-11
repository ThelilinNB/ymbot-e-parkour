from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.sensors import SensorBaseCfg
from isaaclab.sim import schemas
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from .motion_buffer import MotionBuffer, MotionReferenceData
from .motion_reference_manager import MotionReferenceManager


@configclass
class MotionBufferCfg:
    """运动缓冲区基础配置。

    具体的 AMASS/AIST++/生成式 motion buffer 配置会继承或组合该配置。
    """

    # 实例化时使用的类；默认是抽象基类 MotionBuffer。
    class_type: type = MotionBuffer

    clip_joint_ref_to_robot_limits: bool = False
    """是否把参考关节位置裁剪到机器人关节限位内。

    当原始 motion 数据与机器人模型限位不完全一致时，开启它可以避免 reset 或
    tracking 时出现不可达关节角。
    """


@configclass
class MotionReferenceManagerCfg(SensorBaseCfg):
    """运动参考管理器的配置类。

    该类用于配置运动参考数据的加载、处理和管理，支持多种运动数据源（如AMASS、AIST++等），
    并提供数据增强、多进程处理和可视化等功能。
    """

    class_type: type = MotionReferenceManager
    """指定实例化的类类型，默认为MotionReferenceManager。"""

    data_class_type: type = MotionReferenceData
    """运动参考数据的类类型。使用此配置可以覆盖默认的运动参考数据类。"""

    robot_model_path: str | None = None
    """机器人模型(URDF)路径，用于构建机器人运动学链。

    如果为None，则假定motion_data文件已经是机器人模型的形式，无需重定向。
    """

    link_of_interests: Sequence[str] | None = None
    """需要关注的链接列表。

    如果设置了此参数，将计算这些链接在base_link坐标系下的位姿。
    通常包括关键的身体部位，如骨盆、躯干、四肢关节等。
    """

    num_frames: int = 1
    """生成命令的帧数。

    指定预取多少帧的未来运动数据，用于提供前瞻性的运动参考。
    """

    data_start_from: Literal["one_frame_interval", "current_time"] = "one_frame_interval"
    """数据起始时间点的选择。

    - "one_frame_interval": 第0帧位于 `t+frame_interval_s`（下一帧）
    - "current_time": 第0帧位于 `t`（当前帧）

    由于之前的实验结果，默认设置为"one_frame_interval"，这样可以提供更平滑的运动过渡。
    """

    frame_interval_s: float | Sequence[float] = 0.1
    """帧间隔时间（秒）。

    定义运动数据帧之间的时间间隔。如果提供列表，则在环境重置时从列表范围内随机选择帧间隔。
    这可以增加训练的多样性，模拟不同的运动速度。
    """

    update_period: float | Sequence[float] = 0.0
    """运动缓冲区时间索引的更新周期（秒）。

    控制运动参考数据更新的频率。如果提供两个浮点数的列表/元组，则在重置时为每个环境初始化采样。
    """

    update_period_sample_strategy: Literal["uniform", "uniform_frame_limits"] | None = "uniform"
    """更新周期的采样策略。将使用update_period的范围进行采样。

    - None: 不进行更新周期采样。（如果提供列表，则使用最小的update_period）
    - "uniform": 从update_period范围内均匀采样。
    - "uniform_frame_limits": 忽略`update_period`，在整个运动帧序列的最长时间范围内均匀采样。
    """

    motion_buffers: dict[str, MotionBufferCfg] = {}
    """要构建的所有类型运动缓冲区的字典。

    键为缓冲区名称（如"run_walk"），值为对应的MotionBufferCfg配置。
    支持同时加载多种类型的运动数据，便于任务切换和数据混合。
    """

    mp_split_method: Literal["None", "Even", "Segment"] = "None"
    """多进程环境下分割整个运动数据的方法。

    进程间只通信rank/world_size和权重信息。
    ## 选项：
        - "None": 不分割运动数据。推荐每个进程中的运动缓冲区被动地将运动数据加载到GPU内存中。
        - "Even": 在进程间均匀分割运动数据。如果按顺序放置所有轨迹，轨迹分配给每个进程的方式如下：
            （假设有4个进程）
                1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, ...
        - "Segment": 将运动数据分割成段，并将每段分配给每个进程。
            （假设有4个进程）
                1, 1, 1, 1, 1, ...., 2, 2, 2, 2, 2, ...., 3, 3, 3, 3, 3, ...., 4, 4, 4, 4, 4, ...
    """

    ### 数据增强 ###
    symmetric_augmentation_joint_mapping: Sequence[int] | None = None
    """用于对称增强运动数据的关节索引映射。

    定义如何重新排列关节顺序以实现左右对称的数据增强。
    例如：[1, 0, 2, ...] 表示将第0个关节和第1个关节交换位置。
    """
    symmetric_augmentation_joint_reverse_buf: Sequence | None = None
    """用于对称增强运动数据的关节反转缓冲区。

    定义哪些关节在对称翻转后需要反转其角度符号（因为左右对称时某些关节的旋转方向相反）。
    值为1表示不反转，-1表示反转。如果为None，则不执行对称增强。
    """
    symmetric_augmentation_link_mapping: Sequence[int] | None = None
    """链接映射按照`link_of_interests`的顺序定义。

    用于对称增强时重新排列关注链接的顺序，确保左右对称的链接能够正确对应。
    """

    ### 可视化 ###
    reference_prim_path: str | None = None
    """参考机器人的USD Prim路径。

    要激活机器人模型可视化，请在场景中生成另一个与任何其他对象无碰撞的关节体
    （但可以在查看器中可视化）。然后提供该参考关节体的prim路径。
    如果为None，则不显示参考机器人。
    """

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/MotionReference",
        markers={
            "root_frame_ref": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd",
                scale=(0.15, 0.15, 0.15),
            ),
            "link_ref": sim_utils.SphereCfg(
                radius=0.04,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            ),
            "relative_link_ref": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd",
                scale=(0.05, 0.05, 0.05),
            ),
        },
    )
    """链接参考和基座姿态参考的可视化配置。

    定义了三种可视化标记：
    - root_frame_ref: 根坐标系参考（彩色坐标轴）
    - link_ref: 链接位置参考（绿色球体）
    - relative_link_ref: 相对链接参考（小坐标轴）
    """

    visualizing_marker_types: list[str] = []
    """要可视化的标记类型列表。

    ## 可用选项：
        - 'root' 用于根变换（显示机器人整体位姿）
        - 'links' 用于链接变换（显示各关键链接位置）
        - 'relative_links' 用于相对链接变换（显示相对于根的链接位姿）
    """

    visualizing_robot_offset: Sequence[float] = (0.0, 0.0, 0.0)
    """为了减少真实机器人和参考机器人之间的重叠，可以偏移参考机器人。

    定义参考机器人相对于真实机器人的偏移量(x, y, z)。
    """

    visualizing_robot_from: Literal["aiming_frame", "reference_frame"] = "aiming_frame"
    """获取和设置参考机器人状态的数据源。

    - 'aiming_frame': 获取目标帧索引并从motion_reference数据中选择
    - 'reference_frame': 直接从motion_reference.reference_frame获取参考状态

    'aiming_frame'模式通常用于AMP等需要预测未来状态的任务，
    'reference_frame'模式用于直接跟随参考运动的任务。
    """


@configclass
class NoCollisionPropertiesCfg(schemas.CollisionPropertiesCfg):
    """禁用碰撞的 PhysX collision properties 配置。

    常用于参考机器人可视化体：它需要显示在场景中，但不应该和真实机器人或环境碰撞。
    """

    # False 表示该 prim 不参与碰撞。
    collision_enabled: bool = False
