"""虚拟障碍物模块，不一定生成真实碰撞体，而是给传感器/奖励提供几何穿透查询。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from .edge_cylinder_cfg import (
    EdgeCylinderCfg,
    GreedyconcatEdgeCylinderCfg,
    PluckerEdgeCylinderCfg,
    RansacEdgeCylinderCfg,
    RayEdgeCylinderCfg,
)
from .virtual_obstacle_base import VirtualObstacleBase, VirtualObstacleCfg
