"""虚拟障碍物模块，不一定生成真实碰撞体，而是给传感器/奖励提供几何穿透查询。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import math
import numpy as np
import os
import random
import torch
import trimesh
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from numpy.linalg import norm
from typing import TYPE_CHECKING

import cv2
from pxr import UsdGeom, UsdPhysics
from sklearn.cluster import DBSCAN

import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors import patterns
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from instinctlab.utils.warp.cylinder import CylinderSpatialGrid

from .virtual_obstacle_base import VirtualObstacleBase

if TYPE_CHECKING:
    from .edge_cylinder_cfg import (
        EdgeCylinderCfg,
        GreedyconcatEdgeCylinderCfg,
        PluckerEdgeCylinderCfg,
        RansacEdgeCylinderCfg,
        RayEdgeCylinderCfg,
    )


class EdgeCylinder(VirtualObstacleBase):
    """基于 mesh 锐边生成虚拟圆柱障碍物的基础实现。"""

    def __init__(self, cfg: EdgeCylinderCfg):
        # 保存配置，并把角度阈值单独取出，供 generate 中筛选锐边。
        self.cfg: EdgeCylinderCfg = cfg
        self.angle_threshold = cfg.angle_threshold

    def generate(self, mesh: trimesh.Trimesh, device="cpu") -> None:
        """从地形 mesh 中检测锐边，并把锐边保存成虚拟圆柱障碍物。

        Args:
            mesh: 待分析的地形 trimesh。
            device: 保存 torch 张量和 CylinderSpatialGrid 的设备。

        Returns:
            内部会生成 edge_end_points，形状为 (num_edges, 6)：
            前 3 维是边起点 xyz，后 3 维是边终点 xyz。
        """
        # trimesh.face_adjacency_angles 是相邻三角面之间的夹角。
        angles = mesh.face_adjacency_angles
        # 配置里用角度制，这里转成弧度制，方便和 trimesh 输出比较。
        threshold = np.deg2rad(self.angle_threshold)
        # 夹角超过阈值的相邻面公共边视为“锐边”。
        sharp_mask = angles > threshold
        if not np.any(sharp_mask):
            edge_end_points = np.empty((0, 6), dtype=np.float32)
            print("[WARNING] No sharp edges detected.")
        else:
            # face_adjacency_edges 保存每个相邻面公共边的两个顶点索引。
            sharp_edges = mesh.face_adjacency_edges[sharp_mask]

            # 根据顶点索引查真实 xyz 坐标。
            v = mesh.vertices
            # 拼成 (num_edges, 6)：[x0, y0, z0, x1, y1, z1]。
            edge_coords = np.hstack([v[sharp_edges[:, 0]], v[sharp_edges[:, 1]]])
            # 子类可在 process_edges 中进一步合并、过滤或拟合边缘。
            edge_end_points = self.process_edges(edge_coords)
            print(f"Detected {edge_end_points.shape[0]} edges after processing.")
        # 记录设备，并把最终边缘段转成 torch 张量用于后续可视化/查询。
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.edges_pyt = torch.tensor(edge_end_points, dtype=torch.float32, device=self.device)
        # 创建圆柱空间网格：每条边段加一个半径，变成 (x0,y0,z0,x1,y1,z1,r)。
        # 后续查询点穿透时，CylinderSpatialGrid 可以快速找附近圆柱，而不用全量遍历。
        if edge_end_points.size > 0:
            self.cylinders = CylinderSpatialGrid(
                cylinders=np.concatenate(
                    [
                        edge_end_points,
                        np.ones_like(edge_end_points[:, :1]) * self.cfg.cylinder_radius,
                    ],
                    axis=1,
                ),
                num_grid_cells=self.cfg.num_grid_cells,
                device=self.device,
            )
        else:
            self.cylinders = None

    def disable_visualizer(self):
        # 如果已经创建可视化 marker，就隐藏它；没有创建则什么都不做。
        if hasattr(self, "_cylinder_visualizer"):
            self._cylinder_visualizer.set_visibility(False)

    def visualize(self):
        # 没有检测到边缘时，无需可视化。
        if self.edges_pyt.numel() == 0:
            return

        if not hasattr(self, "_cylinder_visualizer"):
            # 延迟创建 VisualizationMarkers，只有真的打开 debug_vis 时才占用资源。
            self._cylinder_visualizer = VisualizationMarkers(self.cfg.visualizer)
            # marker 的 cylinder 默认沿 z 轴，后续要把它转到边缘方向；这里先准备一个 y 轴 90 度旋转。
            self._cylinder_rotate_y_90 = math_utils.quat_from_angle_axis(
                angle=torch.tensor([np.pi / 2], device=self.device),
                axis=torch.tensor([[0.0, 1.0, 0.0]], device=self.device),
            )  # shape (1, 4)

        # 圆柱中心点是边段起点/终点的中点。
        trans = (self.edges_pyt[:, :3] + self.edges_pyt[:, 3:6]) / 2
        # 计算每条边缘方向向量。
        direction = self.edges_pyt[:, 3:6] - self.edges_pyt[:, :3]
        default_direction = torch.zeros_like(direction)
        default_direction[:, 0] = 1.0
        # 默认方向设为 x 轴，将 x 轴旋转到真实边缘方向。
        normalized_direction = direction / torch.norm(direction, dim=-1, keepdim=True)  # arrow-direction
        axis = torch.cross(default_direction, normalized_direction, dim=-1)
        dot_prod_ = torch.sum(default_direction * normalized_direction, dim=-1)
        angle = torch.acos(torch.clamp(dot_prod_, -1.0, 1.0))
        quat = math_utils.quat_from_angle_axis(
            angle,
            axis,
        )
        quat = math_utils.quat_mul(quat, self._cylinder_rotate_y_90.expand(quat.shape[0], -1))
        # scale 的 z 维对应 cylinder 长度，x/y 对应圆柱半径。
        scales = torch.ones(len(self.edges_pyt), 3, device=self.device)
        scales[:, 0] = self.cfg.cylinder_radius
        scales[:, 1] = self.cfg.cylinder_radius
        scales[:, 2] = torch.norm(direction, dim=-1)
        self._cylinder_visualizer.visualize(
            translations=trans,
            orientations=quat,
            scales=scales,
        )
        self._cylinder_visualizer.set_visibility(True)

    def get_points_penetration_offset(self, points):
        # 如果存在圆柱加速结构，就查询每个点相对圆柱的穿透 offset；否则返回零偏移。
        return (
            self.cylinders.get_points_penetration_offset(points)
            if self.cylinders is not None
            else torch.zeros_like(points, device=self.device)
        )

    def process_edges(self, edge_coords: np.ndarray) -> np.ndarray:
        """处理原始锐边坐标。

        Args:
            edge_coords: 形状 (num_edges, 6) 的原始锐边端点。

        Returns:
            处理后的边缘端点；基础类默认不做额外处理。
        """
        return edge_coords


class PluckerEdgeCylinder(EdgeCylinder):
    """用 Plücker 坐标把共线锐边合并成长线段。"""

    def __init__(self, cfg: PluckerEdgeCylinderCfg):
        # Plücker 方法仍然复用 EdgeCylinder 的锐边筛选阈值。
        self.cfg: PluckerEdgeCylinderCfg = cfg
        self.angle_threshold = cfg.angle_threshold

    def process_edges(self, edge_coords: np.ndarray) -> np.ndarray:
        """用 Plücker 坐标处理边缘坐标。

        Args:
            edge_coords: 形状 (num_edges, 6) 的锐边端点。

        Returns:
            合并后的边缘线段端点。
        """
        # p0/p1 分别是每条短边的起点和终点。
        p0 = edge_coords[:, :3]  # shape (N, 3)
        p1 = edge_coords[:, 3:]  # shape (N, 3)

        # d_norm 是单位方向向量，描述直线方向。
        d = p1 - p0
        lengths = np.linalg.norm(d, axis=1, keepdims=True)
        d_norm = d / lengths

        # 统一方向符号：同一条直线如果方向相反，也应映射到同一个 Plücker 表示。
        for i, vec in enumerate(d_norm):
            # 找到第一个非零分量，如果是负数就整体翻转方向。
            for comp in vec:
                if abs(comp) < 1e-8:
                    continue
                if comp < 0:
                    d_norm[i] = -vec
                break

        # m 是 Plücker moment，方向 d 和线上一点 p0 可以唯一描述空间直线。
        m = np.cross(d_norm, p0)

        # para = [direction, moment]，四舍五入后便于把同一条直线分到同组。
        para = np.hstack((d_norm, m))  # shape (N, 6)
        para = np.round(para, 6)

        # 找出 Plücker 参数完全相同的边，也就是共线边。
        unique_rows, inv_idx = np.unique(para, axis=0, return_inverse=True)
        groups = {}
        for i, g in enumerate(inv_idx):
            groups.setdefault(g, []).append(i)
        # 每个 group 是一批共线短边的索引。
        same_para_groups = [idx_list for idx_list in groups.values()]
        new_edge_coords = []

        for group in same_para_groups:
            # 选该组第一条边作为参考直线和参考原点。
            d_norm_group = d_norm[group[0]]
            p0_group = p0[group[0]]
            t_group = np.zeros((len(group), 2))  # to store t values for each edge in the group
            # 把每条短边端点投影到参考直线参数 t 上。
            t_group[:, 0] = np.dot(p0[group, :] - p0_group, d_norm_group)
            t_group[:, 1] = np.dot(p1[group, :] - p0_group, d_norm_group)
            events = []
            for t in t_group:
                # 扫描线事件：区间起点 +1，终点 -1。
                if t[0] < t[1]:
                    events.append((t[0], 1))
                    events.append((t[1], -1))
                else:
                    events.append((t[1], 1))
                    events.append((t[0], -1))
            events.sort(key=lambda x: (x[0], -x[1]))
            count = 0
            prev = None
            raw_results = []

            for point, delta in events:
                # count==1 的区间表示被一条短边覆盖，保留下来形成线段片段。
                if prev is not None and point > prev:
                    if count == 1:
                        raw_results.append([prev, point])
                count += delta
                prev = point

            if not raw_results:
                continue
            else:
                # 把首尾相接的 t 区间合并，减少碎片线段。
                merged = [raw_results[0]]
                for curr in raw_results[1:]:
                    last = merged[-1]
                    if abs(last[1] - curr[0]) < 1e-6:
                        last[1] = curr[1]  # merge segments
                    else:
                        merged.append(curr)
                for segment in merged:
                    # 从 t 参数恢复 3D 端点坐标。
                    pa = p0_group + segment[0] * d_norm_group
                    pb = p0_group + segment[1] * d_norm_group
                    new_edge_coords.append(np.array([pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]]))

        new_edge_coords = np.array(new_edge_coords, dtype=np.float32)
        return new_edge_coords


class RansacEdgeCylinder(EdgeCylinder):
    """用 DBSCAN 聚类 + RANSAC 拟合从锐边端点中提取长线段。"""

    def __init__(self, cfg: RansacEdgeCylinderCfg):
        self.cfg: RansacEdgeCylinderCfg = cfg
        self.angle_threshold = cfg.angle_threshold

    def process_edges(self, edge_coords: np.ndarray) -> np.ndarray:
        """用 RANSAC 从锐边端点中拟合边缘线段。

        Args:
            edge_coords: 形状 (num_edges, 6) 的锐边端点。

        Returns:
            拟合后的线段端点数组。
        """
        # 先把每条边的起点和终点都取出来，形成候选点云。
        endpoints = np.vstack((edge_coords[:, :3], edge_coords[:, 3:]))
        # 去重，避免同一 mesh 顶点在多条边中重复出现。
        unique_endpoints = np.unique(endpoints, axis=0)
        max_iters = self.cfg.max_iter
        thresh = self.cfg.point_distance_threshold

        # 用 DBSCAN 把空间上靠近的端点分成局部簇，避免 RANSAC 在整张地形上乱拟合。
        db = DBSCAN(eps=self.cfg.cluster_eps, min_samples=2, metric="euclidean")
        labels = db.fit_predict(unique_endpoints)

        # 每个 group 是一个点簇，之后独立拟合线段。
        groups = [unique_endpoints[labels == lbl] for lbl in np.unique(labels)]

        all_segments = []

        # 传给进程池的配置必须是普通 dict，避免复杂对象序列化问题。
        cfg_dict = dict(
            max_iter=self.cfg.max_iter,
            point_distance_threshold=self.cfg.point_distance_threshold,
            min_points=self.cfg.min_points,
        )
        # 每个点簇可以独立 RANSAC，使用多进程加速地形导入阶段。
        with ProcessPoolExecutor(max_workers=max(1, os.cpu_count() - 2)) as executor:
            futures = {executor.submit(_fit_segments_for_group, grp, cfg_dict): i for i, grp in enumerate(groups)}
            for future in as_completed(futures):
                segs = future.result()
                if segs:
                    all_segments.extend(segs)

        return np.array(all_segments)


class GreedyconcatEdgeCylinder(EdgeCylinder):
    """把相邻且方向接近的锐边贪心拼接成长线段。"""

    def __init__(self, cfg: GreedyconcatEdgeCylinderCfg):
        self.cfg: GreedyconcatEdgeCylinderCfg = cfg
        self.angle_threshold = cfg.angle_threshold

    def process_edges(self, edge_coords: np.ndarray) -> np.ndarray:
        """将原始短锐边按图连通关系贪心合成长线段。"""

        # edge_coords 是 [p0, p1] 展开的数组，先恢复成所有端点。
        line_pts = edge_coords.reshape(-1, 3)
        # V 是去重后的顶点表，inv_idx 可以把原端点映射回 V 的索引。
        V, inv_idx = np.unique(line_pts, axis=0, return_inverse=True)
        # E_pairs 是每条短边在 V 中的两个顶点索引。
        E_pairs = inv_idx.reshape(-1, 2)

        # 构建无向图邻接表：顶点 -> 与它通过锐边相连的邻居顶点。
        adj_list = {i: set() for i in range(V.shape[0])}
        for u, v in E_pairs:
            if u != v:
                adj_list[u].add(v)
                adj_list[v].add(u)

        # 记录每个顶点还剩多少未消费的边。
        num_edges_V = np.array([len(adj_list[i]) for i in range(V.shape[0])], dtype=int)
        # 只从仍有边的顶点里随机选起点。
        available_edges = set(np.where(num_edges_V > 0)[0])

        # 相邻边方向夹角小于 adjacent_angle_threshold 才会被拼接。
        cos_threshold = np.cos(np.deg2rad(self.cfg.adjacent_angle_threshold))

        processed_edge_coords = []

        def compute_max_distance_to_line_vec(V, v_set):
            """计算 v_set 中所有点到首尾连线的最大距离，用于判断这一段是否近似直线。"""
            A = V[v_set[0]]
            B = V[v_set[-1]]
            AB = B - A
            norm_AB = np.linalg.norm(AB)
            if norm_AB == 0:
                return v_set[0], 0.0
            pts = V[v_set]
            dists = np.linalg.norm(np.cross(pts - A, pts - B), axis=1) / norm_AB
            max_idx = np.argmax(dists)
            return v_set[max_idx], dists[max_idx]

        while available_edges:
            # 随机选一个仍有未处理边的顶点作为当前 polyline 起点。
            selected_vertex = random.choice(list(available_edges))
            v_set = [selected_vertex]

            if adj_list[selected_vertex]:
                # 先拿一个邻居形成初始线段，并从图中消费掉这条边。
                neighbor = next(iter(adj_list[selected_vertex]))
                v_set.append(neighbor)
                adj_list[selected_vertex].remove(neighbor)
                adj_list[neighbor].remove(selected_vertex)
                for vid in [selected_vertex, neighbor]:
                    num_edges_V[vid] -= 1
                    if num_edges_V[vid] == 0:
                        available_edges.discard(vid)

            while True:
                # 反复尝试从 polyline 两端继续延伸。
                find_neighbor = False
                start, end = v_set[0], v_set[-1]

                neighbors = list(adj_list[start])
                if neighbors:
                    # 在 start 端寻找方向与当前首段接近的邻居。
                    dirs = V[start] - V[neighbors]
                    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                    start_dir = V[v_set[1]] - V[start]
                    start_dir /= np.linalg.norm(start_dir)
                    dots = dirs @ start_dir
                    idx = np.where(dots > cos_threshold)[0]
                    if idx.size > 0:
                        # 找到后插到 v_set 前面，并消费这条边。
                        n = neighbors[idx[0]]
                        v_set.insert(0, n)
                        adj_list[start].remove(n)
                        adj_list[n].remove(start)
                        for vid in [start, n]:
                            num_edges_V[vid] -= 1
                            if num_edges_V[vid] == 0:
                                available_edges.discard(vid)
                        find_neighbor = True

                neighbors = list(adj_list[end])
                if neighbors:
                    # 在 end 端寻找方向与当前末段接近的邻居。
                    dirs = V[neighbors] - V[end]
                    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                    end_dir = V[end] - V[v_set[-2]]
                    end_dir /= np.linalg.norm(end_dir)
                    dots = dirs @ end_dir
                    idx = np.where(dots > cos_threshold)[0]
                    if idx.size > 0:
                        # 找到后追加到 v_set 末尾，并消费这条边。
                        n = neighbors[idx[0]]
                        v_set.append(n)
                        adj_list[end].remove(n)
                        adj_list[n].remove(end)
                        for vid in [end, n]:
                            num_edges_V[vid] -= 1
                            if num_edges_V[vid] == 0:
                                available_edges.discard(vid)
                        find_neighbor = True

                if not find_neighbor:
                    # 两端都不能继续延伸时，当前 polyline 结束。
                    break

            while len(v_set) >= self.cfg.min_points:
                # 对当前 polyline 从后往前找一段足够直的子线段。
                for i in range(len(v_set) - 1):
                    max_vi, max_dist = compute_max_distance_to_line_vec(V, v_set[i:])
                    if max_dist < 0.05:
                        break
                if len(v_set) - i >= self.cfg.min_points:
                    # 保留首尾端点作为合并后的长边缘。
                    processed_edge_coords.append(np.concatenate([V[v_set[i]], V[v_set[-1]]]))
                # 剩余前半段继续尝试拆分。
                v_set = v_set[: i + 1]

        return np.array(processed_edge_coords, dtype=np.float32)


class RayEdgeCylinder(VirtualObstacleBase):
    """基于 raycast 深度/法线图检测边缘，再拟合虚拟圆柱障碍物。"""

    def __init__(self, cfg: RayEdgeCylinderCfg):
        # ray 方法不继承 EdgeCylinder，因为它不使用 mesh.face_adjacency_edges，而是通过 raycast 图像检测边缘。
        self.cfg: RayEdgeCylinderCfg = cfg

    def generate(self, mesh: trimesh.Trimesh, device="cpu") -> None:
        """通过多视角 raycast 检测地形边缘，并构建圆柱穿透查询结构。

        Args:
            mesh: 待分析的地形 trimesh。
            device: torch 张量和空间网格所在设备。

        Returns:
            内部保存边缘线段 self.edges_pyt，以及 CylinderSpatialGrid。
        """
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        # 从 trimesh 中取顶点和三角面，并转换成 Warp mesh，供 GPU raycast 使用。
        points = mesh.vertices.astype(np.float32)
        indices = mesh.faces.astype(np.int32)
        wp_mesh = convert_to_warp_mesh(points, indices, device="cuda")

        # 根据地形边界动态调整 ray pattern 的覆盖范围。
        min_bound, max_bound = mesh.bounds
        mesh_size = max_bound - min_bound  # ndarray of shape (3,)

        pattern_cfg = self.cfg.ray_pattern
        pattern_cfg.size = [
            min(mesh_size[:2]) - self.cfg.ray_offset_pos[-1],
            min(mesh_size[:2]) - self.cfg.ray_offset_pos[-1],
        ]

        # 多个旋转轴代表多个倾斜“相机”视角，用来从不同角度观察边缘。
        axes = torch.tensor(
            self.cfg.ray_rotate_axes,
            device=self.device,
        )
        axes = axes / torch.norm(axes, dim=-1, keepdim=True)
        camera_count = axes.shape[0]
        angles = torch.tensor(self.cfg.ray_rotate_angle, device=self.device)
        quats = math_utils.quat_from_angle_axis(angles, axes)
        offset_pos = torch.tensor(self.cfg.ray_offset_pos, device=self.device)

        # 在局部相机坐标系中采样 ray 起点和方向。
        ray_starts, ray_directions = pattern_cfg.func(pattern_cfg, self.device)
        num_rays = ray_directions.shape[0]

        # 将同一组 ray 方向复制到每个相机视角，并用对应四元数旋转。
        quats_rep = quats.unsqueeze(1).repeat(1, num_rays, 1).view(-1, 4)
        dirs_rep = ray_directions.repeat(camera_count, 1)
        rotated_dirs = math_utils.quat_apply(quats_rep, dirs_rep)
        ray_directions_w = rotated_dirs.view(camera_count, num_rays, 3)

        # ray 起点统一加 offset，并复制到每个相机视角。
        ray_starts_w = (ray_starts + offset_pos).repeat(camera_count, 1, 1)
        ray_hits_w, ray_depth, ray_normal, _ = raycast_mesh(
            ray_starts_w,
            ray_directions_w,
            mesh=wp_mesh,
            max_dist=1e6,
            return_distance=True,
            return_normal=True,
        )
        # ray_depth 是每条射线到命中点的深度，后续当作深度图处理。
        distance_to_image_plane = ray_depth

        # raycast 可能产生 NaN/Inf，先用一维插值补齐，避免 Canny 输入中断。
        flat = distance_to_image_plane.flatten()
        idx = torch.arange(flat.numel(), device=flat.device)
        valid = torch.isfinite(flat)
        if (~valid).any():
            # torch 没有通用 interp，这里退到 NumPy 插值。
            interp_np = np.interp(
                idx.cpu().numpy(),
                idx[valid].cpu().numpy(),
                flat[valid].cpu().numpy(),
            )
            interp = torch.from_numpy(interp_np).to(flat.device)
            flat = interp
        distance_to_image_plane = flat.view_as(distance_to_image_plane)
        # 剩余 NaN 用最大深度替代，并整体截断到 max_ray_depth。
        distance_to_image_plane[torch.isnan(distance_to_image_plane)] = self.cfg.max_ray_depth
        distance_to_image_plane = torch.clip(distance_to_image_plane, max=self.cfg.max_ray_depth)
        # 恢复成图像形状：[camera, H, W, 1]。
        depth_image = distance_to_image_plane.view(
            -1,
            int((pattern_cfg.size[0] + 1e-9) / pattern_cfg.resolution) + 1,
            int((pattern_cfg.size[1] + 1e-9) / pattern_cfg.resolution) + 1,
            1,
        )

        # 分别保存深度图 Canny 边缘和法线图 Canny 边缘。
        depth_edges_list = []
        normal_edges_list = []

        # 法线也恢复成图像形状：[camera, H, W, 3]。
        normal_image = ray_normal.view(
            camera_count,
            int((pattern_cfg.size[0] + 1e-9) / pattern_cfg.resolution) + 1,
            int((pattern_cfg.size[1] + 1e-9) / pattern_cfg.resolution) + 1,
            3,
        )

        with ThreadPoolExecutor(max_workers=max(1, os.cpu_count() - 1)) as executor:
            # 每个相机视角的 Canny 边缘检测互相独立，用线程池并行。
            futures = [
                executor.submit(process_camera_edges, i, depth_image, normal_image, self.cfg)
                for i in range(camera_count)
            ]

            # 收集每个视角的深度边缘和法线边缘。
            for future in as_completed(futures):
                de, ne = future.result()
                depth_edges_list.append(de)
                normal_edges_list.append(ne)
        # 堆成 [camera_count, H, W]。
        depth_edges = np.stack(depth_edges_list, axis=0)
        normal_edges = np.stack(normal_edges_list, axis=0)

        # ray 命中点恢复成图像形状，后续根据边缘 mask 抽出 3D 点。
        ray_hit_image = ray_hits_w.view(
            -1,
            int((pattern_cfg.size[0] + 1e-9) / pattern_cfg.resolution) + 1,
            int((pattern_cfg.size[1] + 1e-9) / pattern_cfg.resolution) + 1,
            3,
        )
        points_list = [None] * camera_count
        ray_hits_flat = ray_hit_image.reshape(camera_count, -1, 3).cpu().numpy()

        def process_camera(i):
            """从第 i 个视角的边缘图中抽出对应 3D 命中点。"""
            hits = ray_hits_flat[i]
            valid = np.isfinite(hits).all(axis=1)
            # XOR：保留“深度突变”和“法线突变”不完全重合的点，经验上更像可用边缘候选。
            combined_mask = ((depth_edges[i] > 0) ^ (normal_edges[i] > 0)).flatten()
            mask = valid & combined_mask
            return hits[mask]

        with ThreadPoolExecutor(max_workers=min(camera_count, os.cpu_count() - 1)) as executor:
            # 将每个视角的边缘像素反投影成 3D 候选点。
            futures = {executor.submit(process_camera, i): i for i in range(camera_count)}
            for future in as_completed(futures):
                i = futures[future]
                points_list[i] = future.result()

        # 合并所有视角的边缘候选点。
        points_list = np.concatenate(points_list, axis=0)
        # 过滤过低点，避免把地面附近的噪声/底面边界当成虚拟障碍。
        points_list = points_list[points_list[:, 2] >= self.cfg.cutoff_z_height]
        self.points_list = torch.tensor(points_list, device=self.device)

        # 对候选点云做 DBSCAN 聚类，每个点簇再单独 RANSAC 拟合线段。
        db = DBSCAN(eps=self.cfg.cluster_eps, min_samples=2, metric="euclidean", n_jobs=8)
        labels = db.fit_predict(points_list)

        # 收集每个聚类对应的点集。
        groups = [points_list[labels == lbl] for lbl in np.unique(labels)]

        all_segments = []

        # RANSAC 子进程只需要普通 dict 参数。
        cfg_dict = dict(
            max_iter=self.cfg.max_iter,
            point_distance_threshold=self.cfg.point_distance_threshold,
            min_points=self.cfg.min_points,
        )
        # 每个点簇独立拟合线段，可并行加速。
        with ProcessPoolExecutor(max_workers=max(1, os.cpu_count() - 1)) as executor:
            futures = {executor.submit(_fit_segments_for_group, grp, cfg_dict): i for i, grp in enumerate(groups)}
            for future in as_completed(futures):
                segs = future.result()
                if segs:
                    all_segments.extend(segs)

        # RANSAC 返回 [(start, end), ...]，这里整理成 (N, 6)。
        edge_end_points = np.array(all_segments, dtype=np.float32).reshape(-1, 6)
        self.edges_pyt = torch.tensor(edge_end_points, dtype=torch.float32, device=self.device)
        if torch.numel(self.edges_pyt) == 0:
            print("[WARNING] No sharp edges detected.")
        else:
            print(f"Detected {edge_end_points.shape[0]} edges after processing.")
        # 将拟合线段扩成虚拟圆柱，并建立空间加速结构用于穿透 offset 查询。
        if edge_end_points.size > 0:
            self.cylinders = CylinderSpatialGrid(
                cylinders=np.concatenate(
                    [
                        edge_end_points,
                        np.ones_like(edge_end_points[:, :1]) * self.cfg.cylinder_radius,
                    ],
                    axis=1,
                ),
                num_grid_cells=self.cfg.num_grid_cells,
                device=self.device,
            )
        else:
            self.cylinders = None

    def disable_visualizer(self):
        # 关闭圆柱和候选点两类可视化 marker。
        if hasattr(self, "_cylinder_visualizer"):
            self._cylinder_visualizer.set_visibility(False)
        if hasattr(self, "_points_visualizer"):
            self._points_visualizer.set_visibility(False)

    def visualize(self):
        # 没有拟合出边缘线段时，不显示任何东西。
        if self.edges_pyt.numel() == 0:
            return

        if not hasattr(self, "_cylinder_visualizer"):
            # 延迟创建圆柱 marker，减少默认启动成本。
            self._cylinder_visualizer = VisualizationMarkers(self.cfg.visualizer)
            self._cylinder_rotate_y_90 = math_utils.quat_from_angle_axis(
                angle=torch.tensor([np.pi / 2], device=self.device),
                axis=torch.tensor([[0.0, 1.0, 0.0]], device=self.device),
            )  # shape (1, 4)

        # 圆柱放在边缘线段中心。
        trans = (self.edges_pyt[:, :3] + self.edges_pyt[:, 3:6]) / 2
        # 根据线段方向计算 marker 旋转四元数。
        direction = self.edges_pyt[:, 3:6] - self.edges_pyt[:, :3]
        default_direction = torch.zeros_like(direction)
        default_direction[:, 0] = 1.0
        normalized_direction = direction / torch.norm(direction, dim=-1, keepdim=True)  # arrow-direction
        axis = torch.cross(default_direction, normalized_direction, dim=-1)
        dot_prod_ = torch.sum(default_direction * normalized_direction, dim=-1)
        angle = torch.acos(torch.clamp(dot_prod_, -1.0, 1.0))
        quat = math_utils.quat_from_angle_axis(
            angle,
            axis,
        )
        quat = math_utils.quat_mul(quat, self._cylinder_rotate_y_90.expand(quat.shape[0], -1))
        # x/y 是圆柱半径，z 是圆柱长度。
        scales = torch.ones(len(self.edges_pyt), 3, device=self.device)
        scales[:, 0] = self.cfg.cylinder_radius
        scales[:, 1] = self.cfg.cylinder_radius
        scales[:, 2] = torch.norm(direction, dim=-1)
        self._cylinder_visualizer.visualize(
            translations=trans,
            orientations=quat,
            scales=scales,
        )

        # ray 方法还会显示 Canny/聚类得到的候选边缘点。
        if self.points_list.numel() == 0:
            return

        if not hasattr(self, "_points_visualizer"):
            # 延迟创建点 marker。
            self._points_visualizer = VisualizationMarkers(self.cfg.points_visualizer)

        self._points_visualizer.visualize(
            translations=self.points_list,
        )
        self._cylinder_visualizer.set_visibility(True)
        self._points_visualizer.set_visibility(True)

    def get_points_penetration_offset(self, points):
        # 查询每个点相对边缘圆柱的穿透 offset；没生成圆柱时返回零偏移。
        return (
            self.cylinders.get_points_penetration_offset(points)
            if self.cylinders is not None
            else torch.zeros_like(points, device=self.device)
        )


def process_camera_edges(i, depth_image, normal_image, cfg):
    """处理单个 raycast 视角，分别从深度图和法线图中提取 Canny 边缘。"""

    # 深度图归一化到 0~255，再转 uint8 才能喂给 OpenCV Canny。
    depth_i = depth_image[i, ..., 0].cpu().numpy()
    depth_norm = cv2.normalize(depth_i, None, 0, 255, cv2.NORM_MINMAX)
    depth_uint8 = depth_norm.astype("uint8")
    de = cv2.Canny(depth_uint8, cfg.depth_canny_thresholds[0], cfg.depth_canny_thresholds[1])

    # 法线范围通常在 [-1, 1]，先映射到 [0, 255] 形成伪彩色图。
    norm0 = normal_image[i].cpu().numpy()  # (H, W, 3)
    normal_vis = ((norm0 + 1.0) * 0.5 * 255.0).clip(0, 255).astype("uint8")
    normal_bgr = cv2.cvtColor(normal_vis, cv2.COLOR_RGB2BGR)
    # 接近纯白的区域通常对应无效/背景法线，用 inpaint 补掉，减少 Canny 假边。
    mask = cv2.inRange(normal_bgr, (250, 250, 250), (255, 255, 255))
    normal_bgr = cv2.inpaint(normal_bgr, mask, 3, cv2.INPAINT_TELEA)
    # 转灰度后对法线变化做 Canny。
    gray_n = cv2.cvtColor(normal_bgr, cv2.COLOR_BGR2GRAY)
    ne = cv2.Canny(gray_n, cfg.normal_canny_thresholds[0], cfg.normal_canny_thresholds[1])

    return de, ne


def _fit_segments_for_group(grp, cfg_dict):
    """在一个点簇内用 RANSAC 反复拟合线段。

    Args:
        grp: 形状 (N, 3) 的候选边缘点簇。
        cfg_dict: RANSAC 参数，包含 max_iter / point_distance_threshold / min_points。

    Returns:
        [(seg_start, seg_end), ...]，每个元素是一条拟合线段的起终点。
    """

    max_iters = cfg_dict["max_iter"]
    thresh = cfg_dict["point_distance_threshold"]
    min_points = cfg_dict["min_points"]

    all_segments = []
    # remaining 保存还没被解释为线段 inlier 的点。
    remaining = grp.copy()

    while True:
        best_model = None
        best_inliers_idx = []

        num_remaining = len(remaining)
        if num_remaining < min_points:
            # 剩余点太少，无法可靠拟合新线段。
            break

        # 最多尝试 max_iter 次，但不能超过点对总数。
        max_pairs = num_remaining * (num_remaining - 1) // 2
        n_iters = min(max_iters, max_pairs)
        for _ in range(n_iters):
            # 随机选两点定义一条候选直线。
            i1, i2 = np.random.choice(len(remaining), 2, replace=False)
            p1, p2 = remaining[i1], remaining[i2]
            v = p2 - p1
            n = np.linalg.norm(v)
            if n == 0:
                continue
            v_unit = v / n
            # 点到直线距离：|(p-p1) x v_unit|。
            dists = np.linalg.norm(np.cross(remaining - p1, v_unit), axis=1)
            inliers_idx = np.where(dists < thresh)[0]

            # 保留 inlier 数最多的候选直线。
            if inliers_idx.size > len(best_inliers_idx):
                best_inliers_idx = inliers_idx
                best_model = (p1, v_unit)

        if best_model is None or len(best_inliers_idx) < min_points:
            # 找不到足够点支持的线段，结束当前点簇。
            break

        p1, v_unit = best_model
        inlier_pts = remaining[best_inliers_idx]
        # 把 inlier 投影到直线参数 t 上，取最小/最大 t 作为线段端点。
        t = np.dot(inlier_pts - p1, v_unit)
        tmin, tmax = t.min(), t.max()
        seg_start = p1 + tmin * v_unit
        seg_end = p1 + tmax * v_unit
        all_segments.append((seg_start, seg_end))

        # 移除已解释的 inlier 点，继续在剩余点里寻找下一条线段。
        mask = np.ones(remaining.shape[0], dtype=bool)
        mask[best_inliers_idx] = False
        remaining = remaining[mask]

    return all_segments
