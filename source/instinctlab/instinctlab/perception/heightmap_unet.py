"""感知模型与感知数据处理模块，负责把传感器观测转换为策略或训练可用的中间表示。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HeightMapUNetCfg:
    """高度图 U-Net 的超参数配置。

    这些字段会同时影响训练、推理和模型保存/加载，所以集中放在 dataclass 中管理。
    """

    # 输入通道数：默认 2 通道，通常是归一化后的高度图 + 有效观测 mask。
    in_channels: int = 2
    # 第一层卷积的基础通道数，后续层会按 channel_multipliers 放大。
    base_channels: int = 32
    # 编码器每一层的通道倍率，例如 (1, 2, 4) 表示 32/64/128 通道。
    channel_multipliers: tuple[int, ...] = (1, 2, 4)
    # 网络期望输出的高度图形状，行数在前、列数在后。
    target_shape: tuple[int, int] = (11, 17)
    # 高度归一化均值，用于把原始高度平移到更适合网络学习的分布。
    height_mean: float = 0.0
    # 高度归一化标准差，代码里会做最小值保护，避免除以 0。
    height_std: float = 1.0
    # 从高度图生成边缘监督时的高度差阈值。
    edge_threshold: float = 0.05
    # 与 IsaacLab height_scan 约定一致的高度偏移量。
    height_offset: float = 0.5


class ConvBlock(nn.Module):
    """两个 3x3 卷积组成的基础特征提取块。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Conv -> GroupNorm -> SiLU 重复两次，是轻量 U-Net 中常见的稳定组合。
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 直接把输入张量送入顺序网络，输出形状仍保持相同的 H/W。
        return self.net(x)


class DownBlock(nn.Module):
    """U-Net 编码器中的下采样块。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # MaxPool2d 先降低空间分辨率，再用 ConvBlock 提取更高层语义。
        self.net = nn.Sequential(nn.MaxPool2d(kernel_size=2, ceil_mode=True), ConvBlock(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ceil_mode=True 让奇数尺寸也能被安全下采样，方便后面上采样对齐 skip。
        return self.net(x)


class UpBlock(nn.Module):
    """U-Net 解码器中的上采样块，负责融合 skip connection。"""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        # 上采样后的特征会与编码器同尺度特征拼接，因此输入通道数相加。
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # 先把低分辨率特征插值到 skip 的 H/W，避免因为奇数尺寸产生错位。
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        # 在通道维拼接 skip 与上采样特征，再通过卷积块融合。
        return self.conv(torch.cat((skip, x), dim=1))


class HeightMapUNet(nn.Module):
    """小型 U-Net：部署时用 height_head，训练时可额外用 edge_head 辅助学习地形边缘。"""

    def __init__(self, cfg: HeightMapUNetCfg):
        super().__init__()
        self.cfg = cfg
        # 根据基础通道数和倍率生成每一层通道，例如 32, 64, 128。
        channels = [cfg.base_channels * mult for mult in cfg.channel_multipliers]
        if len(channels) < 2:
            raise ValueError("HeightMapUNet needs at least two channel levels.")

        # stem 负责把原始输入投影到第一层特征空间。
        self.stem = ConvBlock(cfg.in_channels, channels[0])
        # downs 是编码器，每经过一层空间尺寸约减半、通道数增加。
        self.downs = nn.ModuleList(
            DownBlock(channels[i], channels[i + 1]) for i in range(len(channels) - 1)
        )
        # ups 是解码器，按反向顺序逐级恢复空间分辨率并融合 skip。
        self.ups = nn.ModuleList(
            UpBlock(channels[i], channels[i - 1], channels[i - 1])
            for i in range(len(channels) - 1, 0, -1)
        )
        # height_head 输出单通道高度预测，是最终部署最关心的结果。
        self.height_head = nn.Conv2d(channels[0], 1, kernel_size=1)
        # edge_head 输出单通道边缘 logits，通常只在训练时作为辅助损失使用。
        self.edge_head = nn.Conv2d(channels[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # skips 保存编码器每个尺度的特征，供解码器做跳跃连接。
        skips = [self.stem(x)]
        x = skips[-1]
        # 编码阶段：不断下采样，同时把每层结果压入 skips。
        for down in self.downs:
            x = down(x)
            skips.append(x)
        # 解码阶段：忽略最底层本身，只使用更浅层的 skip 来恢复细节。
        for up, skip in zip(self.ups, reversed(skips[:-1])):
            x = up(x, skip)
        # 返回高度预测和边缘 logits；调用方可根据训练/推理场景选择使用。
        return self.height_head(x), self.edge_head(x)


@dataclass
class HeightMapProjector:
    """把世界坐标系中的射线命中点投影成机器人朝向局部高度图。"""

    # 局部网格在机器人前后方向覆盖的物理长度。
    x_size: float
    # 局部网格在机器人左右方向覆盖的物理长度。
    y_size: float
    # 相邻网格点之间的距离。
    resolution: float
    # 高度图行数，对应局部 y 方向。
    rows: int
    # 高度图列数，对应局部 x 方向。
    cols: int
    # 与 height_scan 观测约定对齐的高度偏移。
    height_offset: float = 0.5

    @classmethod
    def from_sensor_cfg(
        cls,
        sensor_cfg: Any,
        target_num_cells: int | None = None,
        height_offset: float = 0.5,
    ) -> "HeightMapProjector":
        # RayCaster pattern_cfg 中保存了扫描区域大小和采样分辨率。
        pattern_cfg = sensor_cfg.pattern_cfg
        x_size = float(pattern_cfg.size[0])
        y_size = float(pattern_cfg.size[1])
        resolution = float(pattern_cfg.resolution)
        # 默认根据物理尺寸/分辨率推导网格点数量，+1 表示两端边界都包含。
        cols = int(round(x_size / resolution)) + 1
        rows = int(round(y_size / resolution)) + 1
        # 如果外部指定了总 cell 数，并且默认推导不匹配，就反推最接近长宽比的网格形状。
        if target_num_cells is not None and rows * cols != target_num_cells:
            rows, cols = infer_grid_shape(target_num_cells, x_size, y_size)
        return cls(x_size=x_size, y_size=y_size, resolution=resolution, rows=rows, cols=cols, height_offset=height_offset)

    @property
    def shape(self) -> tuple[int, int]:
        # 统一暴露为 PyTorch 图像常用的 (rows, cols) 顺序。
        return self.rows, self.cols

    def project_ray_hits(
        self,
        ray_hits_w: torch.Tensor,
        root_pos_w: torch.Tensor,
        heading_w: torch.Tensor,
        reference_z_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """把相机/射线命中点投影到以机器人 yaw 为朝向的局部高度网格。

        返回高度沿用 IsaacLab height_scan 约定：
        reference_z - terrain_z - height_offset。
        无效或未观测到的 cell 会填 0，并通过 valid mask 标出来。
        """
        # 展平成 (batch, hits, xyz)，方便统一处理来自任意 pattern 形状的射线命中点。
        hits = ray_hits_w.reshape(ray_hits_w.shape[0], -1, 3)
        batch_size, num_hits, _ = hits.shape
        device = hits.device

        # 先算命中点相对机器人根位置的水平位移。
        rel_xy = hits[..., :2] - root_pos_w[:, None, :2]
        # heading_w 只使用 yaw，forward 表示机器人前方在世界坐标系的方向。
        forward_w = torch.stack((torch.cos(heading_w), torch.sin(heading_w)), dim=-1)
        # left_w 是机器人左侧方向，与 forward 构成局部平面坐标基。
        left_w = torch.stack((-torch.sin(heading_w), torch.cos(heading_w)), dim=-1)
        # 投影到机器人局部 x/y 坐标，得到“前后/左右”位置。
        local_x = torch.sum(rel_xy * forward_w[:, None, :], dim=-1)
        local_y = torch.sum(rel_xy * left_w[:, None, :], dim=-1)

        # 把连续物理坐标映射到离散网格索引。
        x_idx = torch.round((local_x + self.x_size * 0.5) / self.resolution).long()
        y_idx = torch.round((local_y + self.y_size * 0.5) / self.resolution).long()
        # 有限值且落在网格范围内的命中点才参与高度聚合。
        valid = (
            torch.isfinite(hits).all(dim=-1)
            & (x_idx >= 0)
            & (x_idx < self.cols)
            & (y_idx >= 0)
            & (y_idx < self.rows)
        )

        # 把二维 cell 索引压成一维，便于 scatter_reduce 聚合。
        cell_idx = torch.where(valid, y_idx * self.cols + x_idx, torch.zeros_like(x_idx))
        # 高度定义为参考高度减去地面 z，再减去固定 offset。
        height = reference_z_w[:, None] - hits[..., 2] - self.height_offset
        # 无效点设为 inf，这样 amin 聚合时不会影响有效高度。
        height = torch.where(valid, height, torch.full_like(height, torch.inf))

        num_cells = self.rows * self.cols
        # raw_flat 初始为 inf，表示该 cell 暂时没有任何有效观测。
        raw_flat = torch.full((batch_size, num_cells), torch.inf, device=device, dtype=hits.dtype)
        # 多条射线落到同一 cell 时，取最小高度，等价于保留最接近可行地面的值。
        raw_flat.scatter_reduce_(1, cell_idx, height, reduce="amin", include_self=True)

        # mask_flat 统计每个 cell 是否至少被一个有效命中点观测到。
        mask_flat = torch.zeros((batch_size, num_cells), device=device, dtype=hits.dtype)
        mask_flat.scatter_add_(1, cell_idx, valid.to(hits.dtype))
        mask_flat = (mask_flat > 0).to(hits.dtype)

        # 没有观测到的 cell 从 inf 改成 0，真实有效性由 mask 决定。
        raw_flat = torch.where(torch.isfinite(raw_flat), raw_flat, torch.zeros_like(raw_flat))
        # 恢复为 CNN 需要的 NCHW 形状，其中通道数为 1。
        raw = raw_flat.reshape(batch_size, 1, self.rows, self.cols)
        mask = mask_flat.reshape(batch_size, 1, self.rows, self.cols)
        return raw, mask


def infer_grid_shape(num_cells: int, x_size: float, y_size: float) -> tuple[int, int]:
    """根据 cell 总数和物理长宽比，推断最合理的 (rows, cols)。"""

    # aspect 是目标列/行比例；y_size 加保护值避免极小值导致除零。
    aspect = x_size / max(y_size, 1e-6)
    best: tuple[float, int, int] | None = None
    # 只枚举行数的因子，能整除 num_cells 才是合法网格。
    for rows in range(1, int(num_cells**0.5) + 2):
        if num_cells % rows != 0:
            continue
        cols = num_cells // rows
        # score 越小，说明 cols/rows 越接近物理区域长宽比。
        score = abs(cols / rows - aspect)
        if best is None or score < best[0]:
            best = (score, rows, cols)
    if best is None:
        raise ValueError(f"Cannot infer grid shape for {num_cells} cells.")
    return best[1], best[2]


def normalize_height_map(height: torch.Tensor, cfg: HeightMapUNetCfg) -> torch.Tensor:
    """把原始高度图归一化到网络更容易学习的数值范围。"""

    return (height - cfg.height_mean) / max(cfg.height_std, 1.0e-6)


def denormalize_height_map(height: torch.Tensor, cfg: HeightMapUNetCfg) -> torch.Tensor:
    """把网络输出的归一化高度还原成真实高度尺度。"""

    return height * max(cfg.height_std, 1.0e-6) + cfg.height_mean


def make_unet_input(raw_height: torch.Tensor, valid_mask: torch.Tensor, cfg: HeightMapUNetCfg) -> torch.Tensor:
    """把原始高度和有效性 mask 拼成 U-Net 输入。"""

    # 先归一化高度，让不同地形高度范围不会直接冲击网络训练。
    normalized = normalize_height_map(raw_height, cfg)
    # 未观测 cell 的高度强制置零，避免用无意义数值误导网络。
    normalized = torch.where(valid_mask > 0.5, normalized, torch.zeros_like(normalized))
    # 通道维拼接：第 1 通道是高度，第 2 通道告诉网络哪里是真实观测。
    return torch.cat((normalized, valid_mask), dim=1)


def predict_height_map(
    model: HeightMapUNet,
    raw_height: torch.Tensor,
    valid_mask: torch.Tensor,
    cfg: HeightMapUNetCfg,
) -> torch.Tensor:
    """使用模型补全/预测高度图，并把结果还原到真实高度尺度。"""

    # edge 输出在推理时不需要，所以用下划线丢弃。
    height_norm, _ = model(make_unet_input(raw_height, valid_mask, cfg))
    return denormalize_height_map(height_norm, cfg)


def height_edges(height: torch.Tensor, threshold: float = 0.05) -> torch.Tensor:
    """根据相邻 cell 的高度差生成边缘标签。"""

    # dx/dy 分别保存横向、纵向邻居之间的绝对高度差。
    dx = torch.zeros_like(height)
    dy = torch.zeros_like(height)
    dx[..., :, 1:] = torch.abs(height[..., :, 1:] - height[..., :, :-1])
    dy[..., 1:, :] = torch.abs(height[..., 1:, :] - height[..., :-1, :])
    # 任一方向超过阈值就认为该位置属于地形边缘。
    return ((dx > threshold) | (dy > threshold)).to(height.dtype)


def dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    """Dice loss，适合边缘这类前景稀疏的二分类监督。"""

    # logits 先经过 sigmoid 转成概率，再与 target 计算重叠度。
    prob = torch.sigmoid(logits)
    numerator = 2.0 * torch.sum(prob * target, dim=(1, 2, 3))
    denominator = torch.sum(prob + target, dim=(1, 2, 3)).clamp_min(eps)
    return (1.0 - numerator / denominator).mean()


def edge_bce_dice_loss(edge_logits: torch.Tensor, edge_target: torch.Tensor) -> torch.Tensor:
    """边缘辅助损失：BCE 保证逐点分类，Dice 强化整体重叠。"""

    return F.binary_cross_entropy_with_logits(edge_logits, edge_target) + dice_loss_from_logits(
        edge_logits, edge_target
    )


def save_heightmap_unet(
    path: str | Path,
    model: HeightMapUNet,
    cfg: HeightMapUNetCfg,
    extra: dict[str, Any] | None = None,
) -> None:
    """保存高度图 U-Net 权重、配置和可选附加信息。"""

    # cfg 使用 asdict 转成普通 dict，方便未来不依赖 dataclass 对象直接恢复。
    payload = {"model_state_dict": model.state_dict(), "cfg": asdict(cfg)}
    if extra:
        # extra 可存训练轮数、指标、数据集信息等元数据。
        payload.update(extra)
    path = Path(path)
    # 自动创建父目录，避免保存 checkpoint 时目录不存在。
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_heightmap_unet(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[HeightMapUNet, HeightMapUNetCfg, dict[str, Any]]:
    """从 checkpoint 恢复模型、配置和原始 payload。"""

    payload = torch.load(path, map_location=map_location)
    # 先恢复配置，再按配置重新构建同结构模型。
    cfg = HeightMapUNetCfg(**payload["cfg"])
    model = HeightMapUNet(cfg)
    # 加载训练好的权重。
    model.load_state_dict(payload["model_state_dict"])
    # payload 原样返回，便于调用方读取额外训练信息。
    return model, cfg, payload
