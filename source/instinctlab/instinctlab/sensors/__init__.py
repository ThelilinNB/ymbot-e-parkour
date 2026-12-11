"""项目自定义传感器导出与组合模块。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg

from .noisy_camera import *
from .volume_points import *

GroupedRayCaster = RayCaster
GroupedRayCasterCfg = RayCasterCfg


def get_link_prim_targets(links: list[str], prefix: str = "/World/envs/env_.*/Robot/", suffix: str = "/visuals", **kwargs):
    return [f"{prefix}{link}{suffix}" for link in links]
