"""虚拟障碍物模块，不一定生成真实碰撞体，而是给传感器/奖励提供几何穿透查询。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import torch
import trimesh
from abc import ABC, abstractmethod
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass


@configclass
class VirtualObstacleCfg:
    """虚拟障碍物的基础配置。

    虚拟障碍物不一定会被导入为 PhysX 碰撞体，它更像一个“几何查询对象”：
    传感器或奖励函数可以问它某个点是否穿透，以及应该沿哪个方向推出。
    """

    # 具体实例化哪个 VirtualObstacleBase 子类，例如 EdgeCylinder / RayEdgeCylinder。
    class_type: type = MISSING
    """The class to use for the virtual obstacle."""

    # 调试可视化用的 marker 配置；不需要可视化的实现也可以不使用它。
    visualizer: VisualizationMarkersCfg = MISSING
    """The visualizer configuration for the virtual obstacle."""


class VirtualObstacleBase(ABC):
    """所有虚拟障碍物的抽象基类。

    TerrainImporter 会在导入地形 mesh 时创建这些对象，并调用 generate(mesh)。
    后续 VolumePoints 等传感器会调用 get_points_penetration_offset(points)
    查询每个体积点相对虚拟障碍物的穿透偏移。
    """

    def __init__(self, cfg: VirtualObstacleCfg):
        # 保存配置对象，子类会从 cfg 中读取半径、阈值、可视化 marker 等参数。
        self.cfg = cfg

    @abstractmethod
    def generate(self, mesh: trimesh.Trimesh, device: torch.device | str = "cpu") -> None:
        """根据输入地形 mesh 生成虚拟障碍物内部表示。

        NOTE: 当前接口只传入 terrain mesh，未来如果虚拟障碍物需要更多上下文，可以扩展这里。

        Args:
            mesh: 地形 trimesh，子类会从中提取边缘、平面或其他几何特征。
            device: 结果张量/加速结构所在设备，通常是 "cuda" 或 "cpu"。

        """
        raise NotImplementedError("This method should be implemented by subclasses.")

    @abstractmethod
    def disable_visualizer(self) -> None:
        """关闭虚拟障碍物的调试可视化。

        子类如果创建了 VisualizationMarkers，应在这里把 marker visibility 设为 False。
        """
        raise NotImplementedError("This method should be implemented by subclasses.")

    """
    Operations only after being generated.
    If called before generation, it should skip and print a warning.
    """

    @abstractmethod
    def visualize(self):
        """显示虚拟障碍物的调试几何。

        通常用于把检测到的边缘圆柱、候选点等画到 Isaac Sim 场景里。
        """
        raise NotImplementedError("This method should be implemented by subclasses.")

    @abstractmethod
    def get_points_penetration_offset(self, points: torch.Tensor) -> torch.Tensor:
        """查询一批点相对虚拟障碍物的穿透偏移。

        Args:
            points: 形状为 (N, 3)，每行是一个世界坐标系下的查询点。

        Returns:
            形状为 (N, 3) 的偏移向量。
            没穿透时通常为零；穿透时表示把点从障碍物内部推出所需的方向和距离。
        """
        raise NotImplementedError("This method should be implemented by subclasses.")
