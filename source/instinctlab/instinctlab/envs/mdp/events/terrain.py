from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def register_virtual_obstacle_to_sensor(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    sensor_cfgs: list[SceneEntityCfg] | SceneEntityCfg,
):
    """把 terrain 中的虚拟障碍物注册到传感器。

    terrain 维护 ``virtual_obstacles`` 字典；支持该能力的传感器会在 raycast 或
    感知更新时读取这些虚拟障碍，用于模拟非真实网格中的临时障碍。

    """
    # 允许调用方传入单个 SceneEntityCfg 或列表，内部统一转成列表处理。
    if isinstance(sensor_cfgs, SceneEntityCfg):
        sensor_cfgs = [sensor_cfgs]

    # 直接共享 terrain 的虚拟障碍物字典，保证后续 terrain 更新能被 sensor 看到。
    virtual_obstacles: dict = env.scene.terrain.virtual_obstacles

    for sensor_cfg in sensor_cfgs:
        sensor = env.scene[sensor_cfg.name]
        if not hasattr(sensor, "register_virtual_obstacles"):
            raise ValueError(f"Sensor {sensor_cfg.name} does not support virtual obstacles.")

        # 由具体 sensor 决定如何缓存或使用这些虚拟障碍物。
        sensor.register_virtual_obstacles(virtual_obstacles)
