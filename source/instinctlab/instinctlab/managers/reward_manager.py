"""多奖励组管理器模块。

提供 MultiRewardManager，能够管理多个奖励组（RewardGroup），
每个组拥有独立的奖励项和合并方式，最终返回一个字典型奖励缓冲区。
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from prettytable import PrettyTable
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase, RewardManager, RewardTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .manager_term_cfg import MultiRewardCfg


class MultiRewardManager(RewardManager):
    """多奖励组管理器。

    与标准 RewardManager 类似，但支持将奖励项分为多个组处理。
    每个奖励组的项会被合并（求和或连乘），最终返回的奖励缓冲区为
    形状 (num_envs, num_groups) 的字典，其中每列对应一个奖励组的总奖励。
    """

    def __init__(self, cfg: MultiRewardCfg, env: ManagerBasedRLEnv):
        """初始化多奖励组管理器。

        Args:
            cfg: 多奖励配置对象或字典（dict[str, RewardTermCfg]）。
            env: 强化学习环境实例。
        """
        super().__init__(cfg, env)
        # 初始化每个奖励项的剧集累积值字典，key 格式为 "group_name_term_name"
        self._episode_sums = dict()
        for group_name in self.__group_term_names.keys():
            for term_name in self.__group_term_names[group_name]:
                self._episode_sums["_".join([group_name, term_name])] = torch.zeros(
                    self.num_envs, dtype=torch.float, device=self.device
                )
        # 初始化每个奖励组的时步奖励缓冲区
        self._reward_buf = dict()
        for group_name in self.__group_term_cfgs.keys():
            self._reward_buf[group_name] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # 初始化每个奖励组中各项的单步奖励缓冲区，用于可视化和日志记录
        self._termwise_reward_buf: dict[str, dict[str, torch.Tensor]] = dict()
        self._last_compute_dt = 0.0
        for group_name in self.__group_term_cfgs.keys():
            self._termwise_reward_buf[group_name] = dict()
            for term_name in self.__group_term_names[group_name]:
                self._termwise_reward_buf[group_name][term_name] = torch.zeros(
                    self.num_envs, dtype=torch.float, device=self.device
                )

    def __str__(self) -> str:
        """返回多奖励管理器的可读字符串表示，包含所有组和奖励项的表格信息。"""
        msg = f"<MultiRewardManager> contains {len(self.__group_term_names)} active groups.\n"
        msg += f"and {sum(len(terms) for terms in self.__group_term_names.values())} active reward terms.\n"

        # 创建精美表格展示各奖励项信息
        table = PrettyTable()
        table.title = "Active Reward Group Terms"
        table.field_names = ["Index", "Group", "Name", "Weight"]
        # 设置列对齐方式
        table.align["Group"] = "l"
        table.align["Weight"] = "r"
        # 逐行添加奖励项信息
        index = 0
        for group_name in self.__group_term_names.keys():
            for term_name, term_cfg in zip(self.__group_term_names[group_name], self.__group_term_cfgs[group_name]):
                table.add_row([index, group_name, term_name, term_cfg.weight])
                index += 1
        # 将表格转为字符串
        msg += table.get_string()
        msg += "\n"

        return msg

    """
    属性（Properties）
    """

    @property
    def active_terms(self):
        """返回所有激活奖励项的名称字典，key 为组名，value 为该组的项名列表。"""
        return self.__group_term_names

    @property
    def num_rewards(self) -> int:
        """返回奖励组的数量（即奖励缓冲区的维度数）。"""
        return len(self.__group_term_names)

    """
    操作方法（Operations）
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """重置指定环境，汇总并返回剧集累积奖励统计。

        Args:
            env_ids: 要重置的环境索引列表，为 None 时重置所有环境。

        Returns:
            包含各奖励项在本剧集的统计信息（均值/步均值等）。
        """
        # 解析环境索引，默认为全部环境
        if env_ids is None:
            env_ids = range(self.num_envs)
        # 汇总各奖励项的剧集统计并写入 extras
        extras = {}
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key + "/max_episode_len_s"] = episodic_sum_avg / self._env.max_episode_length_s
            extras["Episode_Reward/" + key + "/sum"] = episodic_sum_avg
            extras["Episode_Reward/" + key + "/timestep"] = torch.mean(
                self._episode_sums[key][env_ids] / self._env.episode_length_buf[env_ids]
            )
            # 重置该项的剧集累积值
            self._episode_sums[key][env_ids] = 0.0
        # 重置所有基于类的奖励项的内部状态
        for group_class_term_cfg in self.__group_class_term_cfgs.values():
            for term_cfg in group_class_term_cfg:
                term_cfg.func.reset(env_ids=env_ids)
        # 返回日志信息
        return extras

    def compute(self, dt: float) -> dict[str, torch.Tensor]:
        """计算当前时步的所有奖励组奖励值。

        Args:
            dt: 本时步的时间步长（秒）。

        Returns:
            奖励缓冲区字典，每个 key 为组名，value 为 shape (num_envs,) 的张量。
        """
        self._last_compute_dt = float(dt)
        # 根据合并方式初始化各组奖励缓冲区
        for group_name in self.__group_term_cfgs.keys():
            term_combine_method = self.__group_term_combine_methods.get(group_name, "sum")
            if term_combine_method == "sum":
                self._reward_buf[group_name][:] = 0.0  # 加和模式初始为0
            elif term_combine_method == "prod":
                self._reward_buf[group_name][:] = dt   # 连乘模式初始为dt
            else:
                raise ValueError(f"Invalid term combine method: {term_combine_method}")
        # 遍历所有奖励组和奖励项，逐项计算并累积
        for group_name, terms_cfgs in self.__group_term_cfgs.items():
            term_combine_method = self.__group_term_combine_methods.get(group_name, "sum")
            clip_range = self.__group_clip_ranges.get(group_name)
            for term_name, term_cfg in zip(self.__group_term_names[group_name], terms_cfgs):
                # 权重为0时跳过（优化）
                if term_cfg.weight == 0.0:
                    # 权重可能被 curriculum 动态改为 0，不能让日志继续显示旧值。
                    self._termwise_reward_buf[group_name][term_name].zero_()
                    continue
                # 调用奖励函数并乘以权重
                value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight
                if clip_range is not None:
                    # 处理 NaN 和 Inf，然后截断到指定范围
                    value = torch.nan_to_num(
                        value,
                        nan=0.0,
                        posinf=clip_range[1],
                        neginf=clip_range[0],
                    )
                    value = torch.clamp(value, min=clip_range[0], max=clip_range[1])
                # 根据合并方式累积奖励
                if term_combine_method == "sum":
                    self._reward_buf[group_name] += value * dt  # 加和：乘以时间步长
                elif term_combine_method == "prod":
                    self._reward_buf[group_name] *= value        # 连乘
                else:
                    raise ValueError(f"Invalid term combine method: {term_combine_method}")
                # 记录单项奖励（用于日志和可视化）
                self._termwise_reward_buf[group_name][term_name] = value  # shape: (num_envs,)
                # 累积到剧集总和
                self._episode_sums["_".join([group_name, term_name])] += value * dt
            if clip_range is not None:
                # 对整组奖励再次截断
                self._reward_buf[group_name].clamp_(min=clip_range[0] * dt, max=clip_range[1] * dt)
        # 返回各组奖励字典
        return self._reward_buf

    @torch.no_grad()
    def get_termwise_reward_means(self, *, dt_scaled: bool = True) -> tuple[list[str], torch.Tensor]:
        """批量返回当前时步各奖励项在所有环境上的均值。

        所有奖励项先在设备上堆叠并归约，调用方可以只进行一次设备到
        CPU 的传输。对于求和型奖励组，默认乘以最近一次 ``compute``
        使用的 ``dt``，因此这些值与环境实际返回的单步奖励尺度一致。
        连乘型奖励组不存在可加的单项贡献，故保持加权项原值。

        Returns:
            ``(names, values)``，其中名称格式为 ``group/term``，values
            为 shape ``(num_terms,)`` 的设备张量。
        """
        names: list[str] = []
        buffers: list[torch.Tensor] = []
        scales: list[float] = []
        for group_name in self.__group_term_cfgs.keys():
            combine_method = self.__group_term_combine_methods.get(group_name, "sum")
            scale = self._last_compute_dt if dt_scaled and combine_method == "sum" else 1.0
            for term_name in self.__group_term_names[group_name]:
                names.append(f"{group_name}/{term_name}")
                buffers.append(self._termwise_reward_buf[group_name][term_name])
                scales.append(scale)

        if not buffers:
            return names, torch.empty(0, dtype=torch.float, device=self.device)
        values = torch.stack(buffers, dim=0).mean(dim=1)
        if dt_scaled:
            values = values * values.new_tensor(scales)
        return names, values

    def get_term_cfg(self, term_name: str, group_name: str | None = None) -> RewardTermCfg:
        """获取指定组、指定奖励项的配置。

        Args:
            term_name: 奖励项名称。
            group_name: 所属奖励组名称。为 None 时使用第一个组。

        Returns:
            奖励项配置对象 RewardTermCfg。
        """
        if group_name is None:
            group_name = list(self.__group_term_names.keys())[0]
        if group_name not in self.__group_term_names:
            raise ValueError(f"Group '{group_name}' not found.")
        if term_name not in self.__group_term_names[group_name]:
            raise ValueError(f"Term '{term_name}' not found in group '{group_name}'.")
        index = self.__group_term_names[group_name].index(term_name)
        return self.__group_term_cfgs[group_name][index]

    def set_term_cfg(self, term_name: str, cfg: RewardTermCfg, group_name: str | None = None) -> None:
        """更新指定奖励组中的奖励项配置。

        Isaac Lab's :class:`modify_reward_weight` curriculum relies on this
        API.  The base ``RewardManager`` stores a flat term list, while this
        manager stores terms by reward group, so the base implementation cannot
        locate our terms.
        """
        if group_name is None:
            group_name = list(self.__group_term_names.keys())[0]
        if group_name not in self.__group_term_names:
            raise ValueError(f"Group '{group_name}' not found.")
        if term_name not in self.__group_term_names[group_name]:
            raise ValueError(f"Reward term '{term_name}' not found in group '{group_name}'.")
        index = self.__group_term_names[group_name].index(term_name)
        self.__group_term_cfgs[group_name][index] = cfg

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        """获取所有激活奖励项的当前值，用于 ManagerLiveVisualizer 实时显示。

        Args:
            env_idx: 要查询的环境索引。

        Returns:
            列表，每项为 (term_name, [value]) 的元组。
        """
        terms = []
        for group_name in self.__group_term_cfgs.keys():
            for term_name in self.__group_term_names[group_name]:
                # 注意：ManagerLiveVisualizer 要求返回 list[tuple[str, Iterable[float]]]
                terms.append(
                    (
                        f"{group_name}-{term_name}",
                        [self._termwise_reward_buf[group_name][term_name][env_idx].cpu().item()],
                    )
                )
        return terms

    """
    内部辅助方法（Helper Functions）
    """

    def _prepare_terms(self):
        """解析配置对象，准备各奖励组及其中每个奖励项，供后续计算使用。

        从 cfg 中读取各组及其项的配置，建立内部查找表：
        - __group_term_names: 各组的项名列表
        - __group_term_cfgs: 各组的项配置列表
        - __group_class_term_cfgs: 各组基于类的项配置列表（用于 reset）
        - __group_term_combine_methods: 各组的合并方式（sum/prod）
        - __group_clip_ranges: 各组的奖励截断范围
        """
        self.__group_term_names: dict[str, list[str]] = dict()
        self.__group_term_cfgs: dict[str, list[RewardTermCfg]] = dict()
        self.__group_class_term_cfgs: dict[str, list[RewardTermCfg]] = dict()
        self.__group_term_combine_methods: dict[str, str] = dict()
        self.__group_clip_ranges: dict[str, tuple[float, float]] = dict()

        # 兼容字典和 configclass 两种配置格式
        if isinstance(self.cfg, dict):
            groups_cfg_items = self.cfg.items()
        else:
            groups_cfg_items = self.cfg.__dict__.items()
        for group_name, group_cfg in groups_cfg_items:
            # 跳过空配置
            if group_cfg is None:
                continue
            # 兼容字典和 configclass 两种配置格式
            if isinstance(group_cfg, dict):
                group_cfg_items = group_cfg.items()
            else:
                group_cfg_items = group_cfg.__dict__.items()
            # 遍历组内所有项
            for term_name, term_cfg in group_cfg_items:
                # 跳过空项
                if term_cfg is None:
                    continue
                # 处理组级别的特殊配置字段
                if term_name == "combine_method":
                    # combine_method 指定本组使用 "sum" 还是 "prod" 合并各奖励项
                    assert isinstance(
                        term_cfg, str
                    ), f"Configuration for the term '{term_name}' in group '{group_name}' is not of type str."
                    self.__group_term_combine_methods[group_name] = term_cfg
                    continue
                if term_name == "clip_range":
                    # clip_range 指定本组奖励的截断范围 (min, max)
                    if (
                        not isinstance(term_cfg, (tuple, list))
                        or len(term_cfg) != 2
                        or term_cfg[0] >= term_cfg[1]
                    ):
                        raise ValueError(
                            f"Reward group '{group_name}' clip_range must be a (min, max) pair. Received: {term_cfg}"
                        )
                    self.__group_clip_ranges[group_name] = (float(term_cfg[0]), float(term_cfg[1]))
                    continue
                # 验证奖励项的类型
                if not isinstance(term_cfg, RewardTermCfg):
                    raise TypeError(
                        f"Configuration for the term '{term_name}' in group '{group_name}' is not of type"
                        f" RewardTermCfg. Received: '{type(term_cfg)}'."
                    )
                # 解析公共参数（如 func、params 等）
                self._resolve_common_term_cfg(term_name, term_cfg, min_argc=1)
                # 将奖励项添加到对应奖励组
                if group_name not in self.__group_term_names:
                    self.__group_term_names[group_name] = list()
                    self.__group_term_cfgs[group_name] = list()
                    self.__group_class_term_cfgs[group_name] = list()
                self.__group_term_names[group_name].append(term_name)
                self.__group_term_cfgs[group_name].append(term_cfg)
                # 如果是基于类的奖励项（ManagerTermBase），单独记录以便调用 reset
                if isinstance(term_cfg.func, ManagerTermBase):
                    self.__group_class_term_cfgs[group_name].append(term_cfg)
