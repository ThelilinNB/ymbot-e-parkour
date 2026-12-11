"""地形生成、导入与配置模块，负责构造并管理训练场景地形。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGenerator

if TYPE_CHECKING:
    from .terrain_generator_cfg import FiledTerrainGeneratorCfg


class FiledTerrainGenerator(TerrainGenerator):
    """会记录每块子地形最终配置的 TerrainGenerator。

    IsaacLab 原始 TerrainGenerator 在生成子地形时会复制 cfg 并写入 difficulty/seed。
    本类额外保存这些“实际使用过”的 cfg，方便训练环境根据机器人所在 row/col 反查地形信息。
    """

    def __init__(self, cfg: FiledTerrainGeneratorCfg, device: str = "cpu"):

        # 按生成顺序保存每块子地形的实际配置。
        # 第 i 行、第 j 列对应索引：i * num_cols + j。
        self._subterrain_specific_cfgs: list[SubTerrainBaseCfg] = []
        # 父类初始化会触发地形生成，因此列表必须在 super().__init__ 之前准备好。
        super().__init__(cfg, device)

    def _get_terrain_mesh(self, difficulty: float, cfg: SubTerrainBaseCfg):
        """拦截单块子地形 mesh 生成过程，并记录该子地形对应的最终 cfg。

        Args:
            difficulty: 当前子地形采样到的难度。
            cfg: 当前子地形的基础配置。
        """
        # 先调用父类生成真实 mesh 和该子地形原点。
        mesh, origin = super()._get_terrain_mesh(difficulty, cfg)
        # >>> NOTE:
        # 父类内部会复制 cfg 并写入 difficulty/seed，但不会把这个修改后的 cfg 暴露出来。
        # 这里复刻这几行，是为了把“生成时真实使用的参数”保存下来。
        cfg = cfg.copy()
        # 把采样到的难度写入 cfg，之后可用于奖励、命令或可视化分析。
        cfg.difficulty = float(difficulty)
        # 记录全局 seed，保证后续复现时能知道当前子地形来源。
        cfg.seed = self.cfg.seed
        # <<< NOTE
        # 追加到列表中，顺序与 TerrainGenerator 生成 row-major 子地形的顺序一致。
        self._subterrain_specific_cfgs.append(cfg)  # since in super function, cfg is a copy of the original config.

        # 保持父类接口：返回 mesh 和 origin。
        return mesh, origin

    @property
    def subterrain_specific_cfgs(self) -> list[SubTerrainBaseCfg]:
        """返回所有子地形的实际配置副本列表。"""

        # 返回浅拷贝，避免调用方直接 append/pop 破坏内部索引关系。
        return self._subterrain_specific_cfgs.copy()  # Return a copy to avoid external modification.

    def get_subterrain_cfg(
        self, row_ids: int | torch.Tensor, col_ids: int | torch.Tensor
    ) -> list[SubTerrainBaseCfg] | SubTerrainBaseCfg | None:
        """根据子地形的行列索引，返回对应的实际配置。

        row_ids/col_ids 可以是单个 int，也可以是 tensor；tensor 输入会返回列表。
        """
        # row-major 索引：第 row 行、第 col 列 -> row * num_cols + col。
        num_cols = self.cfg.num_cols
        idx = row_ids * num_cols + col_ids
        if isinstance(idx, torch.Tensor):
            # tensor 索引用于批量环境；转到 CPU/list 后逐个查表。
            idx = idx.cpu().numpy().tolist()  # Convert to list if it's a tensor.
            return [
                # 越界时返回 None，避免因为异常打断训练流程。
                self._subterrain_specific_cfgs[i] if 0 <= i < len(self._subterrain_specific_cfgs) else None for i in idx
            ]
        if isinstance(idx, int):
            # 单个索引直接返回对应 cfg；越界同样返回 None。
            return self._subterrain_specific_cfgs[idx] if 0 <= idx < len(self._subterrain_specific_cfgs) else None
