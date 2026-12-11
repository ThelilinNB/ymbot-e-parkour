"""
InstinctLab RL 环境核心模块。
在 Isaac Lab 的 ManagerBasedRLEnv 基础上扩展了以下功能：
1. 支持 MultiRewardManager 多奖励组机制
2. 集成 MonitorManager 监控管理器，用于获取更全面的运行统计信息
"""

import torch
from collections.abc import Sequence

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn
from isaaclab.ui.widgets import ManagerLiveVisualizer

from instinctlab.managers import DummyRewardCfg, MultiRewardCfg, MultiRewardManager
from instinctlab.monitors import MonitorManager


class InstinctRlEnv(ManagerBasedRLEnv):
    """InstinctLab 强化学习环境类。

    在基础 ManagerBasedRLEnv 上增加了：
    - 多组奖励管理（MultiRewardManager）：将奖励分为多组，每组返回单独的值
    - 监控管理器（MonitorManager）：记录传感器等额外统计信息
    """

    def load_managers(self):
        """加载所有管理器，包含奖励管理器路由逻辑。

        如果配置中的 rewards 是 MultiRewardCfg 类型，
        则将其替换为 MultiRewardManager 以支持多组奖励计算。
        """
        # 检查是否使用多奖励配置，若是则先保存原配置
        if isinstance(self.cfg.rewards, MultiRewardCfg):
            reward_group_cfg = self.cfg.rewards
            # 临时替换为空占位符配置，让父类正常初始化
            self.cfg.rewards = DummyRewardCfg()
        super().load_managers()
        # 父类初始化完成后，用多奖励管理器替换默认奖励管理器
        if "reward_group_cfg" in locals():
            self.cfg.rewards = reward_group_cfg
            self.reward_manager = MultiRewardManager(self.cfg.rewards, self)
            print("[INFO] Multi-Reward Manager: ", self.reward_manager)

        # 初始化监控管理器
        self.monitor_manager = MonitorManager(self.cfg.monitors, self)
        print("[INFO] Monitor Manager: ", self.monitor_manager)

    def setup_manager_visualizers(self):
        """设置管理器的实时可视化器，在 GUI 中显示监控数据。"""
        super().setup_manager_visualizers()
        # 将监控管理器的可视化器注册到 UI
        self.manager_visualizers["monitor_manager"] = ManagerLiveVisualizer(manager=self.monitor_manager)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """执行一步仿真并更新监控信息。

        Args:
            action: 当前时步的动作张量，shape=(num_envs, action_dim)

        Returns:
            VecEnvStepReturn: 包含 obs、reward、done、info 的元组
        """
        return_ = super().step(action)
        # 更新监控管理器，获取本步的监控指标
        monitor_infos = self.monitor_manager.update(dt=self.step_dt)
        self.extras["step"] = self.extras.get("step", {})
        self.extras["step"].update(monitor_infos)
        return return_

    def _reset_idx(self, env_ids: Sequence[int]):
        """重置指定环境索引的状态，并记录剧集级监控日志。

        Args:
            env_ids: 需要重置的环境索引列表
        """
        # 先获取本剧集的监控统计（在重置前）
        monitor_infos = self.monitor_manager.reset(env_ids, is_episode=True)
        return_ = super()._reset_idx(env_ids)
        # 将监控信息写入 extras["log"] 以供训练器记录
        self.extras["log"] = self.extras.get("log", {})
        self.extras["log"].update(monitor_infos)
        return return_

    """
    属性（Properties）
    """

    @property
    def num_rewards(self) -> int:
        """返回奖励组的数量。若使用标准奖励管理器则返回 1。"""
        return getattr(self.reward_manager, "num_rewards", 1)

