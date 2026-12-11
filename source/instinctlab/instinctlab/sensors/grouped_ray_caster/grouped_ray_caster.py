"""分组 RayCaster 传感器模块，用于在多环境/多 mesh 场景中按环境分组做射线检测。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import logging
import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import regex

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.sensors.ray_caster import MultiMeshRayCaster
from instinctlab.utils.ray_cast import obtain_world_pose_from_view
from isaaclab.sim.views import XformPrimView

from instinctlab.utils.warp.raycast import raycast_mesh_grouped

if TYPE_CHECKING:
    from .grouped_ray_caster_cfg import GroupedRayCasterCfg

# 模块级 logger，用于在 mesh 数量不匹配等情况打印诊断信息。
logger = logging.getLogger(__name__)


class GroupedRayCaster(MultiMeshRayCaster):
    """分组射线传感器。

    它在 MultiMeshRayCaster 基础上增加“环境分组”概念：
    第 i 个环境发出的射线只与第 i 组 mesh 碰撞，避免并行环境之间互相打到对方地形/障碍物。
    """

    cfg: GroupedRayCasterCfg
    """The configuration parameters."""

    def __init__(self, cfg: GroupedRayCasterCfg):
        # 父类会完成 pattern、mesh target、数据缓存等基础初始化。
        super().__init__(cfg)

    def _initialize_warp_meshes(self):
        # 先复用父类逻辑，把 USD mesh 转成 Warp 可 raycast 的 mesh 缓存。
        super()._initialize_warp_meshes()

        # 创建与 flatten 后 mesh transform 一一对应的 Warp mesh id 表。
        # 形状先保持 (num_envs, meshes_per_env)，最后再 flatten 成一维传给自定义 raycast kernel。
        total_meshes_per_env = self._mesh_positions_w.shape[1]
        mesh_wp_ids_tensor = torch.zeros(
            (self._num_envs, total_meshes_per_env),
            dtype=torch.int64,
            device=self._device,
        )

        # mesh_idx 表示当前 target_cfg 在“单环境 mesh 列表”中的起始列。
        mesh_idx = 0
        for target_cfg in self._raycast_targets_cfg:
            # 找到当前 target 配置匹配到的所有 USD prim。
            prims = sim_utils.find_matching_prims(target_cfg.prim_expr)
            ids = []
            for prim in prims:
                prim_path = prim.GetPath().pathString
                # mesh 缓存通常以 env_0 路径为模板保存，所以把 env_12 这类路径归一化为 env_0。
                prim_path_ = regex.sub(r"env_\d+", "env_0", prim_path)
                assert prim_path_ in GroupedRayCaster.meshes, (
                    f"Mesh at prim path {prim_path} (casted to {prim_path_}) not found in the mesh cache"
                    f" {GroupedRayCaster.meshes.keys()}"
                )
                # 保存 Warp mesh 对象的 id，后续 kernel 通过 id 找到真正的几何体。
                ids.append(GroupedRayCaster.meshes[prim_path_].id)

            ids_tensor = torch.tensor(ids, device=self._device, dtype=torch.int64)
            # count 是每个环境下这个 target 配置贡献的 mesh 数。
            count = self._num_meshes_per_env[target_cfg.prim_expr]

            if len(ids) == 1:
                # 全局共享 mesh：每个环境都引用同一个 Warp mesh id。
                mesh_wp_ids_tensor[:, mesh_idx] = ids_tensor[0]
            elif len(ids) == count:
                # 单环境模板 mesh：复制给所有环境使用。
                mesh_wp_ids_tensor[:, mesh_idx : mesh_idx + count] = ids_tensor.unsqueeze(0)
            elif len(ids) == self._num_envs * count:
                # 每个环境都有自己的一组 mesh：reshape 成 (num_envs, count)。
                mesh_wp_ids_tensor[:, mesh_idx : mesh_idx + count] = ids_tensor.view(self._num_envs, count)
            else:
                # 数量不符合预期时不直接崩溃，保留 warning 便于定位配置问题。
                logger.warning(f"Mismatch in mesh counts for {target_cfg.prim_expr}")

            # 移动到下一个 target 在单环境 mesh 列表中的起点。
            mesh_idx += count

        # flatten 后顺序与 mesh_transforms / mesh_inv_transforms 保持一致。
        self._mesh_wp_ids = mesh_wp_ids_tensor.flatten()

    def _initialize_rays_impl(self):
        # 父类生成 ray_starts / ray_directions 等基础射线数据。
        super()._initialize_rays_impl()
        # 再生成每条射线所属的碰撞组，也就是所属环境 id。
        self._create_ray_collision_groups()

    def _create_ray_collision_groups(self):
        """创建 ray group 到 mesh index 的映射缓存。

        给定 group_id：
        s = slice(self._meah_idxs_slice_for_group[group_id], self._meah_idxs_slice_for_group[group_id + 1])
        mesh_ids = self._mesh_idxs_for_group[s]

        mesh_ids 不是 Warp mesh id，而是 mesh_transforms / mesh_inv_transforms / mesh_wp_ids
        这些 flatten 数组中的索引。这样 kernel 就能知道某个环境的射线应该检查哪一段 mesh。
        """

        # 每个环境的所有射线都标记为该环境 id，形状为 (num_envs, num_rays)。
        self._ray_collision_groups = (
            torch.arange(self._num_envs, dtype=torch.int32, device=self._device).unsqueeze(1).repeat(1, self.num_rays)
        )

        # 先建立二维表：(env, mesh_col) -> flatten mesh index，初值 -1 表示未填充。
        _mesh_idxs_for_group = torch.ones(
            (self._mesh_positions_w.shape[0], self._mesh_positions_w.shape[1]),
            dtype=torch.int32,
            device=self._device,
        ).fill_(-1)
        mesh_idx = 0
        total_meshes = self._mesh_positions_w.shape[1]
        for view, target_cfg in zip(self._mesh_views, self._raycast_targets_cfg):
            count = self._num_meshes_per_env[target_cfg.prim_expr]
            # 计算当前 target 在 flatten 数组中的索引。
            # index = env_id * total_meshes + mesh_idx + local_mesh_offset
            # shape 为 (num_envs, count)，每一行就是一个环境的该类 mesh 索引。
            indices = (
                torch.arange(self._num_envs, device=self._device).unsqueeze(1) * total_meshes
                + torch.arange(count, device=self._device).unsqueeze(0)
                + mesh_idx
            )
            # 写回二维表的当前 target 对应列。
            _mesh_idxs_for_group[:, mesh_idx : mesh_idx + count] = indices.int()
            mesh_idx += count
        # flatten 后，每个环境的一段 mesh index 连续排列。
        self._mesh_idxs_for_group = _mesh_idxs_for_group.flatten(
            0, 1
        )  # (num_envs * (global_meshes + local_meshes_per_env))

        # 每个 group 的切片边界：第 g 组从 g*meshes_per_env 到 (g+1)*meshes_per_env。
        # 变量名 meah 保持原代码拼写，避免影响下游调用。
        _meah_idxs_slice_for_group = torch.arange(self._num_envs + 1, dtype=torch.int32, device=self._device)
        _meah_idxs_slice_for_group *= self._mesh_positions_w.shape[1]
        self._meah_idxs_slice_for_group = _meah_idxs_slice_for_group  # (num_envs + 1)

    def _update_mesh_transforms(self, env_ids: torch.Tensor | None = None):
        """更新目标 mesh 的世界位姿缓存。

        Args:
            env_ids: 需要更新的环境 id。当前实现会刷新 view 返回的全部匹配 mesh。
        """
        # mesh_idx 指向当前 target 在 mesh_positions_w / mesh_orientations_w 的列起点。
        mesh_idx = 0
        for view, target_cfg in zip(self._mesh_views, self._raycast_targets_cfg):
            if not target_cfg.track_mesh_transforms:
                # 静态 mesh 不需要每步刷新位姿，只移动列偏移。
                mesh_idx += self._num_meshes_per_env[target_cfg.prim_expr]
                continue

            # 从 XformPrimView 中读取目标 mesh 当前世界位姿。
            pos_w, ori_w = obtain_world_pose_from_view(view, None)
            # 有些 view 会多一个 batch 维，这里压掉使形状统一。
            pos_w = pos_w.squeeze(0) if len(pos_w.shape) == 3 else pos_w
            ori_w = ori_w.squeeze(0) if len(ori_w.shape) == 3 else ori_w

            if target_cfg.prim_expr in MultiMeshRayCaster.mesh_offsets:
                # 父类可能保存了 mesh 导入时的原点偏移，刷新位姿时需要抵消这个 offset。
                pos_offset, ori_offset = MultiMeshRayCaster.mesh_offsets[target_cfg.prim_expr]
                pos_w -= pos_offset
                ori_w = math_utils.quat_mul(ori_offset.expand(ori_w.shape[0], -1), ori_w)

            count = view.count
            if count != 1:  # Mesh is not global, i.e. we have different meshes for each env
                # 非全局 mesh 按环境拆分，得到 (num_envs, count_per_env, pose)。
                count = count // self._num_envs
                pos_w = pos_w.view(self._num_envs, count, 3)
                ori_w = ori_w.view(self._num_envs, count, 4)

            # 写入当前 target 对应的列范围。
            self._mesh_positions_w[:, mesh_idx : mesh_idx + count] = pos_w
            self._mesh_orientations_w[:, mesh_idx : mesh_idx + count] = ori_w  # (w, x, y, z)
            mesh_idx += count

    def _get_mesh_transforms_and_inv_transforms(self):
        """得到 flatten 后的 mesh 正变换和逆变换，供 Warp raycast kernel 使用。"""

        # 正变换由位置和 wxyz 四元数拼成，每个 mesh 一行。
        mesh_transforms = torch.concatenate(
            [self._mesh_positions_w, self._mesh_orientations_w],
            dim=-1,
        ).reshape(
            -1, 7
        )  # (num_envs * (global_meshes + local_meshes_per_env), 7) # (px, py, pz, qw, qx, qy, qz)
        # 计算逆变换：inv(T) = (inv(q) * -p, inv(q))。
        # kernel 可把世界射线变换到 mesh 局部坐标中做求交。
        inv_q = math_utils.quat_inv(self._mesh_orientations_w)
        inv_p = math_utils.quat_apply(inv_q, -self._mesh_positions_w)
        mesh_inv_transforms = torch.concatenate(
            [inv_p, inv_q],
            dim=-1,
        ).reshape(
            -1, 7
        )  # (num_envs * (global_meshes + local_meshes_per_env), 7) # (px, py, pz, qw, qx, qy, qz)
        return mesh_transforms, mesh_inv_transforms

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """刷新 ray caster 输出缓存。

        这里会更新射线起点/方向、mesh 位姿，然后调用分组 raycast kernel 得到命中点。

        Args:
            env_ids: 需要刷新传感器数据的环境 id。
        """
        # 父类逻辑：根据传感器挂载体当前姿态更新世界系射线起点和方向。
        self._update_ray_infos(env_ids)
        # 本类逻辑：同步动态 mesh 的当前位置和姿态。
        self._update_mesh_transforms(env_ids)

        # 将 mesh 位姿整理成 kernel 需要的连续数组。
        mesh_transforms, mesh_inv_transforms = self._get_mesh_transforms_and_inv_transforms()

        # 取任意一个 Warp mesh 对象获得 device；真正要打哪些 mesh 由 mesh_wp_ids 指定。
        mesh_wp = [i for i in GroupedRayCaster.meshes.values()][0]
        # raycast_mesh_grouped 会根据 ray_group_ids 查 group，再根据 group 切片找到对应 mesh 列表。
        self._data.ray_hits_w[env_ids], _, _, _, _ = raycast_mesh_grouped(
            mesh_wp_device=mesh_wp.device,
            mesh_wp_ids=self._mesh_wp_ids,
            mesh_transforms=mesh_transforms,
            mesh_inv_transforms=mesh_inv_transforms,
            ray_group_ids=self._ray_collision_groups[env_ids],
            mesh_idxs_for_group=self._mesh_idxs_for_group,
            meah_idxs_slice_for_group=self._meah_idxs_slice_for_group,
            ray_starts=self._ray_starts_w[env_ids],
            ray_directions=self._ray_directions_w[env_ids],
            max_dist=self.cfg.max_distance,
            min_dist=self.cfg.min_distance,
        )
