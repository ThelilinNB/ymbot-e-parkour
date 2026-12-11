from __future__ import annotations

import os
import torch
import yaml
from typing import TYPE_CHECKING

import joblib

from instinctlab.motion_reference import MotionSequence
from instinctlab.motion_reference.motion_files.amass_motion import AmassMotion

if TYPE_CHECKING:
    from .aistpp_motion_cfg import AistppMotionCfg


class AistppMotion(AmassMotion):
    """AIST++ 动作文件 loader。

    复用 AmassMotion 的大部分构建逻辑，只重写文件列表刷新和单文件读取方式。
    """

    cfg: AistppMotionCfg

    """
    Internal helper functions
    """

    def _refresh_motion_file_list(self):
        """刷新 AIST++ motion 文件列表。"""
        # AIST++ 这里约定 path 指向 motions 目录。
        assert self.cfg.path.endswith("motions"), "The path should end with 'motions'."
        # 默认读取 motions 目录下所有文件。
        self._all_motion_files: list[str] = [os.path.join(self.cfg.path, f) for f in os.listdir(self.cfg.path)]
        if self.cfg.filtered_motion_selection_filepath:
            # 如果提供过滤列表，则只加载列表中的文件名。
            with open(self.cfg.filtered_motion_selection_filepath) as f:
                filtered_files = yaml.safe_load(f)
            self._all_motion_files = [os.path.join(self.cfg.path, f) for f in filtered_files]
        print(f"[AIST++ Motion] {len(self._all_motion_files)} motion files found.")
        assert len(self._all_motion_files) > 0, (
            "No motion files found. Please check the path."
            "The supported file are shown in the source code of this function."
        )

    def _read_motion_file(self, motion_file_idx) -> MotionSequence:
        """读取一个 AIST++ motion 文件并构造成 MotionSequence。"""
        # AIST++ 数据使用 joblib 存储。
        raw_data = joblib.load(self._all_motion_files[motion_file_idx])
        # SMPL pose 序列。
        poses = torch.from_numpy(raw_data["smpl_poses"]).to(self.buffer_device)
        # SMPL root 平移序列。
        root_trans = torch.from_numpy(raw_data["smpl_trans"]).to(self.buffer_device)
        # AIST++ 论文/数据约定帧率为 60Hz。
        framerate = 60.0  # refer to https://arxiv.org/pdf/2101.08779
        # 复用 AMASS 的 SMPL -> MotionSequence 构建逻辑。
        return self._build_motion_sequence_from_smpl(poses, root_trans, framerate)
