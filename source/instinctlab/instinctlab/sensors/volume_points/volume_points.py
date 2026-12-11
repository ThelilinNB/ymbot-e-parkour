"""体积点传感器模块，用采样点表示机器人身体体积并检测虚拟障碍物穿透。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import omni.physics.tensors.impl.api as physx

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import isaaclab.utils.string as string_utils
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors.sensor_base import SensorBase

from .volume_points_data import VolumePointsData

if TYPE_CHECKING:
    from isaaclab.markers import VisualizationMarkersCfg

    from .volume_points_cfg import VolumePointsCfg


class VolumePoints(SensorBase):
    """体积点传感器：在每个刚体上生成一组局部采样点，并检测这些点是否穿透虚拟障碍物。"""

    def __init__(self, cfg: VolumePointsCfg):
        super().__init__(cfg)

        # 初始化时还没有真实点云；具体点模式要等仿真 view 建好后在 _initialize_impl 中生成。
        self._volume_points = None

    """
    Properties
    """

    @property
    def data(self) -> VolumePointsData:
        # 如果缓存已经过期，先触发传感器刷新，保证外部拿到的是当前步数据。
        self._update_outdated_buffers()
        # 返回统一的数据容器，里面保存刚体姿态、体积点位置/速度、穿透偏移等。
        return self._data

    @property
    def num_bodies(self) -> int:
        """Number of bodies with volume points sensors attached."""
        return self._num_bodies

    @property
    def body_names(self) -> list[str]:
        """Ordered names of bodies with volume points sensors attached."""
        prim_paths = self.body_physx_view.prim_paths[: self.num_bodies]
        return [path.split("/")[-1] for path in prim_paths]

    @property
    def body_physx_view(self) -> physx.RigidBodyView:
        """View for the rigid bodies captured (PhysX).

        Note:
            Use this view with caution. It requires handling of tensors in a specific way.
        """
        return self._body_physx_view

    """
    Operations
    """

    def register_virtual_obstacles(self, virtual_obstacles: dict[str, Any]) -> None:
        """注册虚拟障碍物，使传感器能查询体积点的穿透偏移。

        NOTE: 通常由 startup event 调用，因为此时地形和虚拟障碍物已经生成完毕。

        """
        # 保存对象引用；后续刷新时会调用每个 obstacle 的 get_points_penetration_offset。
        self._virtual_obstacles.update(virtual_obstacles)

    def reset(self, env_ids: Sequence[int] | None = None):
        # 复用 SensorBase 的 reset，重置内部时间戳/计数器等状态。
        super().reset(env_ids)
        # 当前类没有额外 reset 状态，省略号仅表示保留扩展位置。
        ...

    def find_bodies(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        """Find bodies in the articulation based on the name keys.

        Args:
            name_keys: A regular expression or a list of regular expressions to match the body names.
            preserve_order: Whether to preserve the order of the name keys in the output. Defaults to False.

        Returns:
            A tuple of lists containing the body indices and names.
        """
        return string_utils.resolve_matching_names(name_keys, self.body_names, preserve_order)

    """
    Implementation
    """

    def _initialize_impl(self):
        super()._initialize_impl()
        # 创建 PhysX simulation view，用来直接读取刚体 transform/velocity 张量。
        self._physics_sim_view = physx.create_simulation_view(self._backend)
        # 以根路径为搜索空间，保证多环境中的刚体都能被 view 匹配到。
        self._physics_sim_view.set_subspace_roots("/")
        # 从 cfg.prim_path 中取最后一级 pattern，用它在模板环境里找具体刚体名称。
        leaf_pattern = self.cfg.prim_path.rsplit("/", 1)[-1]
        template_prim_path = self._parent_prims[0].GetPath().pathString
        body_names = list()
        for prim in sim_utils.find_matching_prims(template_prim_path + "/" + leaf_pattern):
            prim_path = prim.GetPath().pathString
            # 只保留 prim 的最后一级名字，例如 pelvis、left_foot。
            body_names.append(prim_path.rsplit("/", 1)[-1])
        if not body_names:
            raise RuntimeError(f"Sensor at path '{self.cfg.prim_path}' could not find any bodies.")

        # 构造跨环境匹配这些刚体的正则表达式。
        body_names_regex = r"(" + "|".join(body_names) + r")"
        body_names_regex = f"{self.cfg.prim_path.rsplit('/', 1)[0]}/{body_names_regex}"
        # PhysX view 接受 glob 风格路径，所以把常见的 .* 转为 *。
        body_names_glob = body_names_regex.replace(".*", "*")

        # 为所有目标刚体创建 RigidBodyView，后续可批量读取姿态和速度。
        self._body_physx_view = self._physics_sim_view.create_rigid_body_view(body_names_glob)

        # PhysX view.count 包含所有环境，因此除以环境数得到单环境刚体数量。
        self._num_bodies = self.body_physx_view.count // self._num_envs
        # 如果数量对不上，说明路径匹配或 PhysX view 构建出了问题。
        if self._num_bodies != len(body_names):
            raise RuntimeError(
                "Failed to initialize volume points sensor for specified bodies."
                f"\n\tInput prim path    : {self.cfg.prim_path}"
                f"\n\tResolved prim paths: {body_names_regex}"
            )

        # 由 points_generator 生成单个刚体局部坐标系下的体积采样点模式，形状为 (P, 3)。
        self._volume_points_pattern: torch.Tensor = self.cfg.points_generator.func(self.cfg.points_generator).to(
            self.device
        )  # (P, 3)
        # 创建传感器数据缓存：N 个环境、B 个刚体、每个刚体 P 个体积点。
        self._data: VolumePointsData = VolumePointsData.make_zero(
            num_envs=self._num_envs,
            num_bodies=self._num_bodies,
            point_num_each_body=self._volume_points_pattern.shape[0],
            device=self.device,
        )

        # 虚拟障碍物在地形导入后注册进来；初始化时先放空字典。
        self._virtual_obstacles: dict = dict()

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """刷新指定环境的传感器缓存。"""

        # 如果传入的 env_ids 覆盖所有环境，就用 slice(None) 避免不必要的索引张量开销。
        if len(env_ids) == self._num_envs:
            env_ids = slice(None)

        # 第一步：根据刚体当前姿态/速度计算体积点世界坐标和速度。
        self._refresh_volume_points(env_ids)
        # 第二步：用虚拟障碍物查询每个点的穿透偏移。
        self._refresh_penetration_offset(env_ids)

    def _refresh_volume_points(self, env_ids: Sequence[int] | None = None) -> None:
        """刷新体积点位置和速度；env_ids 为 None 时刷新所有环境。"""

        # PhysX 返回 xyz + xyzw 四元数；先 reshape 成 (env, body, 7)。
        body_poses = self.body_physx_view.get_transforms().view(-1, self.num_bodies, 7)[env_ids]  # (N_, B, 7)
        # 速度为线速度 xyz + 角速度 xyz，reshape 成 (env, body, 6)。
        body_vels = self.body_physx_view.get_velocities().view(-1, self.num_bodies, 6)[env_ids]  # (N_, B, 6)
        # 保存刚体世界坐标位置。
        self._data.pos_w[env_ids] = body_poses[..., :3]  # (N_, B, 3)
        # PhysX 四元数是 xyzw，IsaacLab 数学工具习惯 wxyz，因此这里做格式转换。
        self._data.quat_w[env_ids] = math_utils.convert_quat(body_poses[..., 3:], to="wxyz")  # (N_, B, 4)
        # 保存刚体线速度和角速度。
        self._data.vel_w[env_ids] = body_vels[..., :3]  # (N_, B, 3)
        self._data.ang_vel_w[env_ids] = body_vels[..., 3:]  # (N_, B, 3)

        # 把 env/body 两个维度暂时合并，便于一次性调用 transform_points。
        N_B = self._data.pos_w[env_ids].shape[0] * self._data.pos_w[env_ids].shape[1]  # (N_*B)
        # 将局部体积点 pattern 复制到每个刚体，并按刚体位姿变换到世界坐标。
        points_pos_w = math_utils.transform_points(
            self._volume_points_pattern.unsqueeze(0).expand(N_B, -1, -1),  # (N_*B, P, 3)
            self._data.pos_w[env_ids].flatten(0, 1),  # (N_*B, 3)
            self._data.quat_w[env_ids].flatten(0, 1),  # (N_*B, 4)
        ).reshape(
            *self._data.pos_w[env_ids].shape[:2], self._data.point_num_each_body, 3
        )  # (N_, B, P, 3)
        self._data.points_pos_w[env_ids] = points_pos_w
        # 点速度先继承刚体质心线速度。
        points_vel_w = self._data.vel_w[env_ids].unsqueeze(-2).expand_as(points_pos_w).clone()  # (N_, B, P, 3)
        # 再加上角速度造成的切向速度：v_point = v_body + omega x r。
        points_vel_w += torch.linalg.cross(
            self._data.ang_vel_w[env_ids].unsqueeze(-2),
            (points_pos_w - self._data.pos_w[env_ids].unsqueeze(-2)),
            dim=-1,
        )  # (N_, B, P, 3)
        self._data.points_vel_w[env_ids] = points_vel_w

    def _refresh_penetration_offset(self, env_ids: Sequence[int]) -> None:
        """刷新体积点穿透偏移；偏移向量通常表示把点推出障碍物所需的方向和距离。"""

        # 取出当前环境的穿透 offset 缓冲，并先清零，表示默认没有穿透。
        penetration_offset_buf: torch.Tensor = self._data.penetration_offset[env_ids]
        penetration_offset_buf[:] = 0.0
        # 单独维护最大穿透深度，便于多个虚拟障碍物同时存在时保留最严重的一项。
        penetration_depth_buf = torch.zeros_like(penetration_offset_buf[..., 0])  # (N_, B, P)

        for virtual_obstacle in self._virtual_obstacles.values():
            # 对当前障碍物查询所有点的穿透 offset；输入需要展平成 (N_*B*P, 3)。
            penetration_offset = virtual_obstacle.get_points_penetration_offset(
                self._data.points_pos_w[env_ids].flatten(0, 2)
            )  # (N_*B*P, 3)
            # 恢复成 (env, body, point, xyz)，与数据缓存形状一致。
            penetration_offset = penetration_offset.reshape(self._data.points_pos_w[env_ids].shape)  # (N_, B, P, 3)
            # offset 的范数就是穿透深度。
            penetration_depth = torch.norm(penetration_offset, dim=-1)  # (N_, B, P)
            # 如果当前障碍物造成的穿透更深，就覆盖原来的记录。
            mask = penetration_depth > penetration_depth_buf  # (N_, B, P)
            penetration_depth_buf[mask] = penetration_depth[mask]
            penetration_offset_buf[mask] = penetration_offset[mask]

        # 把最终保留下来的最大穿透 offset 写回数据容器。
        self._data.penetration_offset[env_ids] = penetration_offset_buf

    def _set_debug_vis_impl(self, debug_vis: bool):
        # 设置可视化 marker 的显示状态；父类只管理回调注册，不直接管 marker 可见性。
        if debug_vis:
            # 第一次打开 debug 可视化时才创建 marker，避免默认消耗资源。
            if not hasattr(self, "points_visualizer"):
                self.points_visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            # 显示所有体积点 marker。
            self.points_visualizer.set_visibility(True)
        else:
            # 关闭 debug 可视化时隐藏 marker，但保留对象方便下次复用。
            if hasattr(self, "points_visualizer"):
                self.points_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # 如果仿真 view 已失效，直接返回，避免 Isaac Sim 回调时访问空 view。
        if self.body_physx_view is None:
            return

        # 展平成 (N_*B*P, 3)，VisualizationMarkers 接受一批世界坐标点。
        points = self._data.points_pos_w.view(-1, 3)  # (N_*B*P, 3)
        # penetration_offset 非零的点认为处于穿透状态，用不同 marker index 显示。
        penetrated = torch.norm(self._data.penetration_offset.view(-1, 3), dim=-1) > 0.0  # (N_*B*P,)

        # 如果没有任何穿透点，补一个不可见意义上的占位点，保证 marker index 集合稳定。
        if not torch.any(penetrated):
            points = torch.cat([points, torch.zeros_like(points[:1])], dim=0)
            penetrated = torch.cat([penetrated, torch.tensor([True], device=self.device)], dim=0)

        # marker_indices=0/1 通常对应普通点/穿透点两种颜色或形状。
        self.points_visualizer.visualize(
            translations=points,
            marker_indices=penetrated.long(),
        )

    """
    Internal simulation callbacks.
    """

    def _invalidate_initialize_callback(self, event):
        """仿真场景重建或失效时，清理本类持有的 view/visualizer。"""

        # 先让父类清理基础传感器状态。
        super()._invalidate_initialize_callback(event)
        # 删除可视化对象，下次打开 debug 时重新创建。
        if hasattr(self, "points_visualizer"):
            delattr(self, "points_visualizer")
        # PhysX view 已经不再可靠，置空以强制后续重新初始化。
        self._physics_sim_view = None
        self._body_physx_view = None
