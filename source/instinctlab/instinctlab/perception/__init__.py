"""感知模型与感知数据处理模块，负责把传感器观测转换为策略或训练可用的中间表示。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from .heightmap_unet import (
    HeightMapProjector,
    HeightMapUNet,
    HeightMapUNetCfg,
    denormalize_height_map,
    edge_bce_dice_loss,
    height_edges,
    load_heightmap_unet,
    make_unet_input,
    normalize_height_map,
    predict_height_map,
    save_heightmap_unet,
)

__all__ = [
    "HeightMapProjector",
    "HeightMapUNet",
    "HeightMapUNetCfg",
    "denormalize_height_map",
    "edge_bce_dice_loss",
    "height_edges",
    "load_heightmap_unet",
    "make_unet_input",
    "normalize_height_map",
    "predict_height_map",
    "save_heightmap_unet",
]
