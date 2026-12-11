"""体积点传感器模块，用采样点表示机器人身体体积并检测虚拟障碍物穿透。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from .points_generator_cfg import Grid3dPointsGeneratorCfg
from .volume_points import VolumePoints
from .volume_points_cfg import VOLUME_POINTS_VISUALIZER_CFG, VolumePointsCfg
