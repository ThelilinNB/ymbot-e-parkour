"""分组 RayCaster 传感器模块，用于在多环境/多 mesh 场景中按环境分组做射线检测。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from isaaclab.sensors.ray_caster import RayCasterCfg

from instinctlab.sensors.noisy_camera import NoisyRayCasterCamera as GroupedRayCasterCamera
from instinctlab.sensors.noisy_camera import NoisyRayCasterCameraCfg as GroupedRayCasterCameraCfg

GroupedRayCasterCfg = RayCasterCfg


def get_link_prim_targets(links: list[str], prefix: str = "/World/envs/env_.*/Robot/", suffix: str = "/visuals", **kwargs):
    return [f"{prefix}{link}{suffix}" for link in links]
