"""地形生成、导入与配置模块，负责构造并管理训练场景地形。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from isaaclab.terrains import TerrainGeneratorCfg as TerrainGeneratorCfgBase
from isaaclab.utils import configclass

from .terrain_generator import FiledTerrainGenerator


@configclass
class FiledTerrainGeneratorCfg(TerrainGeneratorCfgBase):
    class_type: type = FiledTerrainGenerator
