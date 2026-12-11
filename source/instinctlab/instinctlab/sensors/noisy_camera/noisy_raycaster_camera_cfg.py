"""带噪声相机传感器模块，在 IsaacLab 相机输出基础上加入深度/外参等扰动。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from isaaclab.sensors.ray_caster import RayCasterCamera, RayCasterCameraCfg, RayCasterCfg
from isaaclab.utils import configclass

from .noisy_camera_cfg import NoisyCameraCfgMixin
from .noisy_raycaster_camera import NoisyRayCasterCamera


@configclass
class NoisyRayCasterCameraCfg(NoisyCameraCfgMixin, RayCasterCameraCfg):
    """
    Configuration class for the NoisyRayCasterCamera sensor and manages image transforms and their parameters.
    """

    class_type: type = NoisyRayCasterCamera
