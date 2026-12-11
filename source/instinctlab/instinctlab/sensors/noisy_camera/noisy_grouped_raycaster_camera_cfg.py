"""带噪声相机传感器模块，在 IsaacLab 相机输出基础上加入深度/外参等扰动。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from isaaclab.utils import configclass

from ..grouped_ray_caster import GroupedRayCasterCameraCfg
from .noisy_camera_cfg import NoisyCameraCfgMixin
from .noisy_grouped_raycaster_camera import NoisyGroupedRayCasterCamera


@configclass
class NoisyGroupedRayCasterCameraCfg(NoisyCameraCfgMixin, GroupedRayCasterCameraCfg):
    """
    Configuration class for the NoisyGroupedRayCasterCamera sensor and manages image transforms and their parameters.
    """

    class_type: type = NoisyGroupedRayCasterCamera
