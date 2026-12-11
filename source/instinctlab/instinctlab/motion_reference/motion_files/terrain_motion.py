from __future__ import annotations

import os
import torch
import yaml
from typing import TYPE_CHECKING, Sequence

import joblib

from instinctlab.motion_reference import MotionSequence
from instinctlab.motion_reference.motion_files.amass_motion import AmassMotion

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene

    from .terrain_motion_cfg import TerrainMotionCfg


class TerrainMotion(AmassMotion):
    """地形相关 motion 文件 loader。

    它继承 AmassMotion，但额外记录每条 motion 对应的 terrain_id，并在 scene
    匹配后为每个环境采样与 motion 匹配的 terrain origin。

    NOTE: Multi-processing and accepting enable_trajectories() are not supported for now.
    """

    cfg: TerrainMotionCfg

    def enable_trajectories(self, traj_ids: torch.Tensor | slice | None = None) -> None:
        """启用轨迹子集，并同步裁剪 terrain 相关元数据。"""
        if not traj_ids is None:
            # 如果上层做了轨迹切分，terrain_id/origin 信息也必须同步切分。
            self._all_motion_terrain_ids = self._all_motion_terrain_ids[traj_ids]
            self._all_motion_origins_in_scene = self._all_motion_origins_in_scene[traj_ids]
            self._all_motion_num_selectable_origins = self._all_motion_num_selectable_origins[traj_ids]
        # 复用 AmassMotion 的 motion 序列加载逻辑。
        super().enable_trajectories(traj_ids)

    def _refresh_motion_file_list(self):
        """根据 metadata_yaml 刷新 motion 文件列表和 terrain 映射。"""
        # metadata_yaml 同时描述 motion 文件、权重和 terrain_id。
        with open(self.cfg.metadata_yaml) as file:
            self.yaml_data = yaml.safe_load(file)

        # 读取每条 motion 的文件路径。
        self._all_motion_files = [os.path.join(self.cfg.path, f["motion_file"]) for f in self.yaml_data["motion_files"]]
        # 读取每条 motion 的采样权重，缺省为 1。
        self._motion_weights = torch.tensor(
            [float(f.get("weight", 1.0)) for f in self.yaml_data["motion_files"]],
            dtype=torch.float,
            device=self.buffer_device,
        )
        # TerrainMotion 相比 AmassMotion 额外维护每条 motion 对应的 terrain_id。
        self._all_motion_terrain_ids = torch.tensor(
            [int(f["terrain_id"]) for f in self.yaml_data["motion_files"]],
            dtype=torch.int,
            device=self.buffer_device,
        )
        # 每条 motion 可放置的 terrain origin 列表；未匹配前用 NaN 占位。
        self._all_motion_origins_in_scene = (
            torch.ones(
                len(self._all_motion_files),
                self.cfg.max_origins_per_motion,
                3,
                dtype=torch.float,
                device=self.output_device,
            )
            * torch.nan
        )
        # 每条 motion 当前实际可选 origin 数量。
        self._all_motion_num_selectable_origins = (
            torch.ones(len(self._all_motion_files), dtype=torch.int, device=self.output_device) * torch.nan
        )  # type: ignore

    def match_scene(self, scene: InteractiveScene) -> None:
        """从 scene.terrain 中收集每种 terrain_id 对应的 origins。"""
        # 读取地形对象和每个 subterrain 的配置。
        terrain = scene.terrain
        subterrain_specific_cfgs = scene.terrain.subterrain_specific_cfgs
        # 为 YAML 中声明的每个 terrain_id 准备 origin 列表。
        terrain_id_to_origins = {t["terrain_id"]: [] for t in self.yaml_data["terrains"]}
        # 遍历 terrain grid 中所有 subterrain，按 difficulty 映射到 terrain_id。
        # Collect all terrain origins in case some subterrains are from the same terrain_file.
        for row_idx in range(terrain.terrain_origins.shape[0]):
            for col_idx in range(terrain.terrain_origins.shape[1]):
                subterrain_cfg = subterrain_specific_cfgs[row_idx * terrain.terrain_origins.shape[1] + col_idx]
                difficulty = subterrain_cfg.difficulty
                # 根据 difficulty 落到 terrains 列表中的索引。
                terrain_idx = int(
                    min(max(difficulty * len(self.yaml_data["terrains"]), 0), len(self.yaml_data["terrains"]) - 1)
                )
                # 把该 subterrain 的 origin 加到对应 terrain_id。
                terrain_id_to_origins[terrain_idx].append(terrain.terrain_origins[row_idx, col_idx])

        # 根据每条 motion 的 terrain_id，为 motion 填入可选 origins。
        for terrain_id, origins in terrain_id_to_origins.items():
            # 有多少条 motion 绑定到当前 terrain_id。
            num_motion_matched = (self._all_motion_terrain_ids == terrain_id).sum().item()
            num_origins = len(origins)
            if num_origins == 0:
                # 如果某类 terrain 没有生成任何 origin，绑定到该 terrain 的 motion 暂时不可采样。
                print(f"Warning: Terrain {terrain_id} has no origins. Skipping.")
                self._all_motion_num_selectable_origins[self._all_motion_terrain_ids == terrain_id] = 0
                continue
            stacked_origins = torch.stack(origins)  # (num_origins, 3)
            if num_origins > self.cfg.max_origins_per_motion:
                # origin 太多时，为每条 motion 随机采样 max_origins_per_motion 个候选。
                sample_i = torch.randint(0, num_origins, (num_motion_matched, self.cfg.max_origins_per_motion))
                sampled_origins = stacked_origins[sample_i]
                self._all_motion_origins_in_scene[self._all_motion_terrain_ids == terrain_id] = sampled_origins
                self._all_motion_num_selectable_origins[self._all_motion_terrain_ids == terrain_id] = (
                    self.cfg.max_origins_per_motion
                )
            else:
                # origin 数量不超过上限时，全部缓存。
                self._all_motion_origins_in_scene[self._all_motion_terrain_ids == terrain_id, :num_origins] = (
                    stacked_origins
                )
                self._all_motion_num_selectable_origins[self._all_motion_terrain_ids == terrain_id] = num_origins

    def _sample_assigned_env_starting_stub(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """采样环境的 motion 起点，同时采样匹配 terrain origin。"""
        # 先让 AmassMotion 采样 motion id 和起始时间。
        super()._sample_assigned_env_starting_stub(env_ids)
        # 转成当前 buffer 内部局部 env id。
        assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)

        if not hasattr(self, "_assigned_env_origins"):
            # 初始化每个 assigned env 对应的 origin。
            self._assigned_env_origins = torch.zeros(
                self.num_assigned_envs,
                3,
                dtype=torch.float,
                device=self.output_device,
            )

        # 如果采到了没有 origin 的 motion，重新采样到有 origin 的 motion。
        self._safe_motion_resampling(assigned_ids)

        # 为每个 assigned env 从对应 motion 的可选 origins 中采样一个。
        self._sample_assigned_env_origins(assigned_ids)

    def _safe_motion_resampling(self, assigned_ids: Sequence[int] | torch.Tensor) -> None:
        """避免采到没有可用地形 origin 的 motion。"""
        if self._all_motion_num_selectable_origins.isnan().any():
            # scene 还没 match 完，先跳过安全重采样。
            return
        # 当前 assigned env 采到的 motion ids。
        motion_ids = self._assigned_env_motion_selection[assigned_ids]
        # 找出没有可用 origin 的 motion。
        no_origins_mask = self._all_motion_num_selectable_origins[motion_ids] == 0
        # 全局可用 motion 列表：至少有一个 origin。
        all_motion_mask_with_origins = self._all_motion_num_selectable_origins > 0
        all_motion_ids_with_origins = torch.where(all_motion_mask_with_origins)[0]
        if no_origins_mask.any():
            # 对采到不可用 motion 的 env，按 motion_weights 从可用 motion 中重采样。
            re_sample_ids = assigned_ids[no_origins_mask]
            resampled_motion_ids = torch.multinomial(
                self._motion_weights[all_motion_ids_with_origins],
                len(re_sample_ids),
                replacement=True,
            ).to(self.buffer_device)
            self._assigned_env_motion_selection[re_sample_ids] = all_motion_ids_with_origins[resampled_motion_ids]

    def _sample_assigned_env_origins(self, assigned_ids: Sequence[int] | torch.Tensor) -> None:
        """为指定 assigned env 采样 terrain origin。"""
        assert assigned_ids is not None  # type: ignore
        if self._all_motion_num_selectable_origins.isnan().any():
            # scene 还没 match 完，无法采 origin。
            return
        # 当前 env 采到的 motion。
        motion_ids = self._assigned_env_motion_selection[assigned_ids]
        # 在每条 motion 可选 origin 数量范围内均匀采样一个 index。
        sample_i = (
            (torch.rand(len(assigned_ids)).to(self.output_device) * self._all_motion_num_selectable_origins[motion_ids])
            .floor()
            .long()
        )
        # 写入每个 env 的实际 origin。
        self._assigned_env_origins[assigned_ids] = self._all_motion_origins_in_scene[motion_ids, sample_i]

    def _get_motion_based_origin(self, env_origins: torch.Tensor, env_ids: Sequence[int] | torch.Tensor):
        """返回每个 env 与 motion/terrain 匹配后的 origin。

        NOTE: env_origins is ignored in this case since the terrain motion is terrain-dependent.
        """
        # TerrainMotion 不使用 scene.env_origins，而使用 _assigned_env_origins。
        assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)
        return self._assigned_env_origins[assigned_ids]
