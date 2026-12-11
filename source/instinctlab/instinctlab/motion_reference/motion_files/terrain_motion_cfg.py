from __future__ import annotations

import torch
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from isaaclab.utils import configclass

if TYPE_CHECKING:
    from collections.abc import Callable

from instinctlab.motion_reference.motion_reference_cfg import MotionBufferCfg

from .amass_motion_cfg import AmassMotionCfg
from .terrain_motion import TerrainMotion


@configclass
class TerrainMotionCfg(AmassMotionCfg):
    """地形相关 motion 数据配置。

    每条 motion 会在 metadata_yaml 中标注 terrain_id，运行时再根据 scene 中实际生成
    的 subterrain origins 选择合适的起点。
    """

    # 使用 TerrainMotion loader。
    class_type: type = TerrainMotion

    metadata_yaml: str = MISSING
    """包含 motion 与 terrain 匹配关系的 YAML 文件。

    Please refer to the `MotionMatchedTerrainCfg` for the expected structure.
    """

    max_origins_per_motion: int = 16
    """每条 motion 最多缓存多少个可选 terrain origin。

    Due to the subterrain design, each terrain_id will be generated to multiple subterrains. Thus, each motion
    could be put on any of these subterrains. However, to improve the sample efficiency, we need to vectorize the
    sampling of the origins. This parameter controls the maximum number of origins per motion.
    """

    def __post_init__(self) -> None:
        """初始化后检查配置合法性。"""
        # TerrainMotion 使用 metadata_yaml 管理文件列表和权重，不支持 filtered_motion_selection_filepath。
        assert (
            self.filtered_motion_selection_filepath is None
        ), "TerrainMotionCfg does not support filtered_motion_selection_filepath. Please use metadata_yaml instead."
