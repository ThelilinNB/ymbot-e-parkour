"""地形生成、导入与配置模块，负责构造并管理训练场景地形。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import numpy as np
import torch
import trimesh
from typing import TYPE_CHECKING

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGenerator
from isaaclab.terrains import TerrainImporter as TerrainImporterBase
from isaaclab.utils.timer import Timer

if TYPE_CHECKING:
    from .terrain_importer_cfg import TerrainImporterCfg
    from .virtual_obstacle import VirtualObstacleBase


class TerrainImporter(TerrainImporterBase):
    """扩展版地形导入器。

    在 IsaacLab 原始 TerrainImporter 之上增加两件事：
    1. 导入 mesh 后生成虚拟障碍物，供 VolumePoints 等传感器检测穿透。
    2. 支持 hacked_generator，让外部配置仍走 plane 分支，但实际生成自定义地形。
    """

    def __init__(self, cfg: TerrainImporterCfg):
        # 保存所有虚拟障碍物实例，key 通常是配置里的语义名称。
        self._virtual_obstacles = {}
        for name, virtual_obstacle_cfg in cfg.virtual_obstacles.items():
            if virtual_obstacle_cfg is None:
                # 配置项允许为 None，表示该类虚拟障碍物不启用。
                continue
            # 由配置指定 class_type，便于替换不同障碍物实现。
            virtual_obstacle = virtual_obstacle_cfg.class_type(virtual_obstacle_cfg)
            self._virtual_obstacles[name] = virtual_obstacle

        if cfg.terrain_type == "hacked_generator":
            # IsaacLab 基类不认识 hacked_generator，因此先记录真实意图。
            self._hacked_terrain_type = "hacked_generator"
            # 把 terrain_type 暂时改成 plane，让基类初始化流程可以继续走下去。
            cfg.terrain_type = "plane"
        # 基类初始化会根据 cfg.terrain_type 调用 import_ground_plane/import_mesh 等接口。
        super().__init__(cfg)

    @property
    def virtual_obstacles(self) -> dict[str, VirtualObstacleBase]:
        """返回虚拟障碍物字典。

        TODO: 当前命名偏向 edge obstacle，未来可以泛化到更多虚拟几何体。
        """
        # 返回的是字典浅拷贝；对象本身仍是同一批 VirtualObstacleBase 实例。
        return self._virtual_obstacles.copy()

    @property
    def subterrain_specific_cfgs(self) -> list[SubTerrainBaseCfg] | None:
        """从 terrain_generator 读取每块子地形的实际配置。"""

        # 只有自定义 generator 提供 subterrain_specific_cfgs 时才返回，否则返回 None。
        return (
            self.terrain_generator.subterrain_specific_cfgs
            if hasattr(self, "terrain_generator") and hasattr(self.terrain_generator, "subterrain_specific_cfgs")
            else None
        )

    """
    Operations - Import.
    """

    def import_mesh(self, name: str, mesh: trimesh.Trimesh):
        """把 trimesh 地形导入仿真，并在导入前生成虚拟障碍物。

        NOTE: IsaacLab 的 terrain importer 通常只会在启动时调用一次 import_mesh。

        Args:
            name: 导入到仿真中的 mesh 名称。
            mesh: 待导入的 trimesh 对象。
        """
        # 合并重复顶点，减少 mesh 数据冗余。
        mesh.merge_vertices()
        # 删除重复面，避免物理/射线/障碍物生成时遇到重复几何。
        mesh.update_faces(mesh.unique_faces())  # remove duplicate faces
        # 清理不再被任何 face 引用的顶点。
        mesh.remove_unreferenced_vertices()
        # 基于地形 mesh 生成虚拟障碍物。
        # NOTE: 必须在 super().import_mesh 之前生成，因为某些 obstacle 可能会读取或修改 mesh。
        for name, virtual_obstacle in self._virtual_obstacles.items():
            # Timer 会在日志中显示每个障碍物生成耗时，方便排查启动慢的问题。
            with Timer(f"Generate virtual obstacle {name}"):
                virtual_obstacle.generate(mesh, device=self.device)

        # 最后交给 IsaacLab 基类把 mesh 真正导入 USD/仿真场景。
        super().import_mesh(name, mesh)

    def import_ground_plane(self, name: str, size: tuple[float, float] = (2.0e6, 2.0e6)):
        """导入地面平面，或在 hacked_generator 模式下改为生成自定义地形。

        ## NOTE
        这是为了适配自定义任务的控制流 hack：
        不改 IsaacLab 基类代码，只通过重写这个入口把 plane 分支转到自定义 generator。
        """
        if getattr(self, "_hacked_terrain_type", None) == "hacked_generator":
            # hacked_generator 必须提供 terrain_generator 配置，否则不知道如何生成地形。
            if self.cfg.terrain_generator is None:
                raise ValueError("Input terrain type is 'generator' but no value provided for 'terrain_generator'.")
            # 实例化 terrain_generator；如果 cfg 指定 class_type，就使用自定义类，否则退回 IsaacLab 默认类。
            self.terrain_generator = getattr(
                self.cfg.terrain_generator,
                "class_type",
                TerrainGenerator,
            )(cfg=self.cfg.terrain_generator, device=self.device)
            # 将 generator 产出的 terrain_mesh 导入场景；import_mesh 会顺带生成虚拟障碍物。
            self.import_mesh("terrain", self.terrain_generator.terrain_mesh)
            # 使用 generator 给出的每个环境原点，把 env 放到对应子地形上。
            self.configure_env_origins(self.terrain_generator.terrain_origins)
            # 保存平坦 patch 信息，供任务中采样落脚点/目标点等逻辑使用。
            self._terrain_flat_patches = self.terrain_generator.flat_patches
        else:
            # 普通 plane 或基类支持的地形类型，直接走 IsaacLab 默认实现。
            super().import_ground_plane(name, size)

    def set_debug_vis(self, debug_vis: bool) -> bool:
        """设置地形及虚拟障碍物的 debug 可视化开关。

        Args:
            vis: True 开启可视化，False 关闭可视化。
        """
        # 先让基类处理地形自身的 debug 可视化。
        results = super().set_debug_vis(debug_vis)

        for name, virtual_obstacle in self._virtual_obstacles.items():
            if debug_vis:
                # 开启时显示虚拟障碍物，例如边缘圆柱、禁入区域等。
                virtual_obstacle.visualize()
            else:
                # 关闭时禁用对应 visualizer，避免场景里残留调试标记。
                virtual_obstacle.disable_visualizer()

        return results

    def configure_env_origins(self, origins: np.ndarray | torch.Tensor | None = None):
        """配置每个并行环境的原点。

        Args:
            origins: 环境原点，形状为 (num_envs, 3)。
        """
        if origins is None and getattr(self, "_hacked_terrain_type", None) == "hacked_generator":
            # hacked_generator 模式下，None 可能来自基类初始化流程；此时真正的 origins 稍后由 generator 提供。
            pass
        else:
            # 其他情况保持基类行为。
            return super().configure_env_origins(origins)
