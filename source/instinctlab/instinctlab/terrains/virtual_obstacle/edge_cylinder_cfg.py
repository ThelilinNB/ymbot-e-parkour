"""虚拟障碍物模块，不一定生成真实碰撞体，而是给传感器/奖励提供几何穿透查询。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import math
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.sensors import patterns
from isaaclab.utils import configclass

from .edge_cylinder import GreedyconcatEdgeCylinder, PluckerEdgeCylinder, RansacEdgeCylinder, RayEdgeCylinder
from .virtual_obstacle_base import VirtualObstacleCfg


@configclass
class EdgeCylinderCfg(VirtualObstacleCfg):
    """基于 mesh 锐边生成“虚拟圆柱障碍物”的通用配置。"""

    # 具体算法类，由子配置指定，例如 PluckerEdgeCylinder、RansacEdgeCylinder。
    class_type: type = MISSING
    """The class to use for the edge detector."""
    # 相邻三角面夹角超过该阈值时，认为公共边是“锐边/危险边缘”。
    angle_threshold: float = 70.0
    """The angle threshold to consider an edge as sharp."""

    # 把每条检测到的边缘扩成半径为 cylinder_radius 的虚拟圆柱。
    # VolumePoints 查询时，如果点落进圆柱内，就认为脚/腿穿透边缘危险区域。
    cylinder_radius: float = 0.2
    """The radius of the edge cylinder, which is used to treat the edge cylinders as a virtual obstacle."""
    # CylinderSpatialGrid 使用的空间哈希/网格数量；越大查询更细，但内存/构建成本也更高。
    num_grid_cells: int = 64**3
    """The number of grid cells to use for spatial partitioning of the edge cylinders.
    Usually the power of 2, e.g., 64^3 = 262144.
    """

    # 调试可视化：每条边缘圆柱用半透明蓝色 cylinder marker 显示。
    visualizer: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/edgeMarkers",
        markers={
            "cylinder": sim_utils.CylinderCfg(
                radius=1,
                height=1,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.9), opacity=0.2),
            )
        },
    )


@configclass
class PluckerEdgeCylinderCfg(EdgeCylinderCfg):
    """Plücker 直线合并算法的边缘圆柱配置。

    适合把共线、方向相同的很多短边合并成更少的长边缘段。
    """

    class_type: type = PluckerEdgeCylinder
    """The class to use for the sharp edge detector."""


@configclass
class RansacEdgeCylinderCfg(EdgeCylinderCfg):
    """RANSAC 直线拟合算法的边缘圆柱配置。

    先把锐边端点聚类，再在每个点簇里用 RANSAC 拟合一条或多条边缘线段。
    """

    class_type: type = RansacEdgeCylinder

    # 每个点簇中最多随机采样多少对点来拟合直线。
    max_iter: int = 500
    """The maximum number of iterations."""

    # 点到候选直线的距离小于该值时，视为 RANSAC inlier。
    point_distance_threshold: float = 0.04
    """The distance threshold to consider a point as an inlier."""

    # 少于 min_points 个 inlier 的线段会被丢弃，避免把噪声点拟合成障碍物。
    min_points: int = 5
    """The minimum number of points required to fit."""

    # DBSCAN 聚类半径，用来把相近的边缘端点分成局部点簇。
    cluster_eps: float = 0.08
    """The maximum distance between points in a cluster."""


@configclass
class GreedyconcatEdgeCylinderCfg(EdgeCylinderCfg):
    """贪心拼接算法的边缘圆柱配置。

    它把 mesh 锐边看成图结构，然后沿相邻且方向接近的边一路拼接成长线段。
    """

    class_type: type = GreedyconcatEdgeCylinder

    # 两条相邻边方向夹角小于该阈值时，认为可以拼到同一条长边缘。
    adjacent_angle_threshold: float = 30.0
    """The angle threshold to consider two edges as adjacent."""

    # 保留字段：用于判断点到线段的距离是否足够近。
    point_distance_threshold: float = 0.06
    """The distance threshold to consider a point as an inlier."""

    # 拼接出的线段至少需要包含多少个顶点，否则视为太短/不稳定。
    min_points: int = 5
    """The minimum number of points in one line."""


@configclass
class RayEdgeCylinderCfg(VirtualObstacleCfg):
    """基于多视角 raycast 深度图/法线图的边缘圆柱配置。

    这种方法不直接用 mesh face adjacency，而是从多个倾斜视角向地形打射线，
    在深度图和法线图上做 Canny 边缘检测，再把边缘像素反投影成 3D 点并拟合线段。
    """

    class_type: type = RayEdgeCylinder

    # 拟合出的边缘线段同样会被扩成虚拟圆柱障碍物。
    cylinder_radius: float = 0.2
    """The radius of the edge cylinder, which is used to treat the edge cylinders as a virtual obstacle."""
    num_grid_cells: int = 64**3
    """The number of grid cells to use for spatial partitioning of the edge cylinders.
    Usually the power of 2, e.g., 64^3 = 262144.
    """
    # RANSAC 拟合边缘线段的最大迭代次数。
    max_iter: int = 500
    """The maximum number of iterations."""

    # ray 方法得到的点更密，所以默认点到线距离阈值更小。
    point_distance_threshold: float = 0.005
    """The distance threshold to consider a point as an inlier."""

    # 一条拟合线段至少需要多少个边缘点支持。
    min_points: int = 15
    """The minimum number of points required to fit."""

    # 边缘点 DBSCAN 聚类半径。
    cluster_eps: float = 0.08
    """The maximum distance between points in a cluster."""

    # raycast 采样图案：默认在水平网格上向下打射线。
    ray_pattern: patterns.GridPatternCfg = patterns.GridPatternCfg(
        resolution=0.01,
        size=[6, 6],
        direction=(0.0, 0.0, -1.0),
    )
    """The pattern to use for ray sampling."""

    # ray 起点整体抬高的位置，z=1.0 表示从地形上方打向 mesh。
    ray_offset_pos: list[float] = [0.0, 0.0, 1.0]
    """The offset position of the rays."""

    # 多个虚拟相机/ray 视角的旋转轴，用来从不同倾斜方向观察边缘。
    ray_rotate_axes: list[list[float]] = [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
    ]

    # 每个旋转轴对应的旋转角度。
    ray_rotate_angle: list[float] = [math.pi * 0.25, math.pi * 0.25, math.pi * 0.25, math.pi * 0.25]
    """The axes and angles to rotate the rays."""

    # 深度图最大截断距离，过远/无效命中会被裁到该值。
    max_ray_depth: float = 8.0
    """The maximum depth of the rays to sample."""

    # 深度图 Canny 阈值，主要检测深度突变边缘。
    depth_canny_thresholds: list[float] = [250, 300]
    """The thresholds for the Canny edge detector to detect edges in the depth image."""

    # 法线图 Canny 阈值，主要检测表面朝向突变边缘。
    normal_canny_thresholds: list[float] = [80, 250]
    """The thresholds for the Canny edge detector to detect edges in the normal image."""

    # 过滤接近地面的边缘点，避免把地面纹理/底面噪声拟合成障碍物。
    cutoff_z_height: float = 0.1
    """The height threshold to filter out rays that are too close to the ground."""

    # 边缘圆柱可视化配置。
    visualizer: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/edgeMarkers",
        markers={
            "cylinder": sim_utils.CylinderCfg(
                radius=1,
                height=1,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.9), opacity=0.2),
            )
        },
    )

    # ray 方法额外可视化边缘候选点，方便判断 Canny/聚类是否合理。
    points_visualizer: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/edgePoints",
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=0.01,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.5, 0.5)),
            ),
        },
    )
