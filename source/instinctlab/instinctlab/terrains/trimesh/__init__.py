"""三角网格地形生成模块，用 trimesh 组合台阶、坡面、障碍等几何地形。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from .mesh_terrains_cfg import (
    MotionMatchedTerrainCfg,
    PerlinMeshFloatingBoxTerrainCfg,
    PerlinMeshRandomMultiBoxTerrainCfg,
)
