"""
监控管理器模块。

提供三个核心类：
- MonitorSensor: 基于场景传感器的监控基类（在每个仿真步中采集数据）
- MonitorTerm: 基于管理器的监控基类（在每个环境步中采集数据）
- MonitorManager: 统一管理所有监控项的管理器
"""

from __future__ import annotations

import math
import torch
from abc import abstractmethod
from prettytable import PrettyTable
from typing import TYPE_CHECKING, Sequence

import omni.physics.tensors.impl.api as physx

from isaaclab.managers import ManagerBase, ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import SensorBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MonitorSensor(SensorBase):
    """场景传感器型监控基类。

    每个仿真步（sim step）调用 `_update_buffers_impl` 采集数据，
    子类需要实现 `_update_buffers_impl` 和 `get_log` 方法。
    """

    def _initialize_impl(self):
        """初始化传感器，创建 PhysX 仿真视图。"""
        super()._initialize_impl()
        # 创建 PhysX 仿真视图对象，用于直接访问物理仿真数据
        self._physics_sim_view = physx.create_simulation_view(self._backend)

    # def _update_buffers_impl(self, env_ids: Sequence[int]):
    #     子类在此处实现数据采集逻辑

    @abstractmethod
    def get_log(self, is_episode=False) -> dict[str, float]:
        """返回当前监控数据。

        Args:
            is_episode: 若为 True，返回剧集级（episode）统计；否则返回步级统计。
        """
        pass

    def _invalidate_initialize_callback(self, event):
        """重置（失效）回调，清理 PhysX 仿真视图引用。"""
        super()._invalidate_initialize_callback(event)
        self._physics_sim_view = None


class MonitorTerm(ManagerTermBase):
    """管理器项型监控基类。

    每个环境步（env step）调用 `update` 方法采集数据，
    子类需要实现 `update` 和 `get_log` 方法。
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        """初始化监控项。

        Args:
            cfg: 监控项配置。
            env: RL 环境实例。
        """
        super().__init__(cfg, env)
        self._env: ManagerBasedRLEnv = env  # 保存环境引用

    def update(self, *args, **kwargs):
        """每个环境步后调用，采集当前步的环境数据。子类可按需覆写。"""
        pass

    def reset_idx(self, env_ids: Sequence[int] | slice):
        """重置指定环境的监控状态（占位方法，子类按需覆写）。"""
        pass

    @abstractmethod
    def get_log(self, is_episode=False) -> dict[str, float]:
        """返回当前监控数据。

        Args:
            is_episode: 若为 True，返回剧集级统计；否则返回步级统计。
        """
        pass


class MonitorManager(ManagerBase):
    """监控管理器，统一管理所有 MonitorTerm 和 MonitorSensor。

    在每个 env.step 后调用 update()，在每个 reset 后调用 reset()，
    将所有监控项的日志数据汇总后写入 extras 供训练器记录。
    """

    _env: ManagerBasedRLEnv  # 类型注解，用于类型检查

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        """初始化监控管理器。

        Args:
            cfg: 监控配置（configclass 或 None）。
            env: RL 环境实例。
        """
        self._terms: dict[str, MonitorTerm] = dict()  # 存储所有监控项
        super().__init__(cfg, env)
        self._monitor_data = dict()  # 存储最近一次的监控数据

    def __str__(self) -> str:
        """返回监控管理器的可读字符串表示，含所有监控项的表格信息。"""
        msg = f"<MonitorManager> contains {len(self._terms)} active groups.\n"

        # 创建精美表格展示监控项信息
        table = PrettyTable()
        table.title = "Active Monitor Terms"
        table.field_names = ["Index", "Name", "Func"]
        table.align["Group"] = "l"
        table.align["Weight"] = "r"
        index = 0
        for term_name in self._terms.keys():
            term = self._terms[term_name]
            if isinstance(term, MonitorTerm):
                func = term.__class__.__name__  # 显示类名
            else:
                func = term.__name__            # 显示函数名
            table.add_row([index, term_name, func])
            index += 1
        msg += table.get_string()
        msg += "\n"

        return msg

    """
    属性（Properties）
    """

    @property
    def active_terms(self) -> dict[str, MonitorTerm]:
        """返回所有激活的监控项字典。"""
        return self._terms

    @property
    def has_debug_vis_implementation(self) -> bool:
        """是否实现了调试可视化（始终返回 True）。"""
        return True

    """
    操作方法（Operations）
    """

    def update(self, *args, dt, **kwargs):
        """在每个环境步（env step）后调用，更新所有监控项并返回步级日志。

        Args:
            dt: 本时步的时间步长（秒）。

        Returns:
            步级监控日志字典，key 格式为 "Step_Monitor/{term_name}_{key}"。
        """
        monitor_infos = dict()
        for term_name, term in self._terms.items():
            if isinstance(term, MonitorTerm):
                term.update(*args, dt=dt, **kwargs)  # MonitorTerm 需要手动 update
            # MonitorSensor 的 update 由 sensor_manager 自动处理
            log = term.get_log(is_episode=False)
            for key, value in log.items():
                monitor_infos[f"Step_Monitor/{term_name}_{key}"] = value
        return monitor_infos

    def reset(self, env_ids: Sequence[int], is_episode=False):
        """在每次环境重置时调用，收集并返回剧集级监控日志。

        Args:
            env_ids: 被重置的环境索引列表。
            is_episode: 是否为剧集结束时的重置。

        Returns:
            剧集级监控日志字典，key 格式为 "Episode_Monitor/{term_name}_{key}"。
        """
        monitor_infos = dict()
        for term_name, term in self._terms.items():
            if isinstance(term, MonitorTerm):
                term.reset_idx(env_ids)  # 重置该项的内部状态
            log = term.get_log(is_episode=is_episode)
            for key, value in log.items():
                monitor_infos[f"Episode_Monitor/{term_name}_{key}"] = value
        return monitor_infos

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        """获取所有监控项的当前值，用于 ManagerLiveVisualizer 实时显示。

        Args:
            env_idx: 要查询的环境索引（当前未使用，保留接口兼容性）。

        Returns:
            列表，每项为 (term_name, [value1, value2, ...]) 的元组。
        """
        iterable_terms = []
        for term_name, term in self.active_terms.items():
            if isinstance(term, MonitorTerm):
                term_data = term.get_log(is_episode=False)
                term_data_list = []
                for data in term_data.values():
                    if isinstance(data, torch.Tensor):
                        data = data.cpu().item()  # 转为 Python float
                    # 过滤 NaN 和 Inf，避免可视化出错
                    if not (math.isnan(data) or math.isinf(data)):
                        term_data_list.append(data)
                    else:
                        term_data_list.append(0.0)
                if term_data_list:
                    iterable_terms.append((term_name, term_data_list))
        return iterable_terms

    def _prepare_terms(self):
        """解析配置对象，初始化所有监控项。

        支持两种监控项类型：
        1. SceneEntityCfg：直接从 scene 中获取传感器对象（MonitorSensor）
        2. 普通配置：解析 func 函数，作为 MonitorTerm 使用
        """
        # 兼容字典和 configclass 两种格式
        if isinstance(self.cfg, dict):
            cfg_items = self.cfg.items()
        else:
            cfg_items = self.cfg.__dict__.items()
        for term_name, term_cfg in cfg_items:
            if isinstance(term_cfg, SceneEntityCfg):
                # 从场景中获取对应名称的传感器对象
                term = self._env.scene[term_cfg.name]
            else:
                # 解析普通监控项配置（func 等参数）
                self._resolve_common_term_cfg(term_name, term_cfg, min_argc=1)
                term = term_cfg.func
            self._terms[term_name] = term

