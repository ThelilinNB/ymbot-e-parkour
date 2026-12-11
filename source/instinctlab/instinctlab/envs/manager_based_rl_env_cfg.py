"""
InstinctLab RL 环境配置模块。
定义了扩展自 Isaac Lab ManagerBasedRLEnvCfg 的环境配置基类，
新增了 UI 窗口类型绑定和监控管理器配置。
"""

from isaaclab.envs.manager_based_rl_env_cfg import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from instinctlab.envs.ui import InstinctLabRLEnvWindow


@configclass
class InstinctLabRLEnvCfg(ManagerBasedRLEnvCfg):
    """InstinctLab 强化学习环境配置基类，采用 manager-based 工作流。

    继承自 ManagerBasedRLEnvCfg，并扩展了以下功能：
    - 绑定了自定义的 UI 窗口类 InstinctLabRLEnvWindow
    - 新增了监控管理器配置属性 monitors
    """

    # UI 设置：指定环境运行时使用的 UI 窗口类
    ui_window_class_type: type | None = InstinctLabRLEnvWindow
    """UI 窗口类，继承自 ManagerBasedRLEnvWindow，在 Isaac Lab 界面中显示额外控件。"""

    # 监控设置：配置监控管理器，用于记录训练期间的额外统计信息
    monitors: object | None = None
    """监控管理器配置对象。

    详见 :class:`instinctlab.monitors.MonitorManager`。
    设置为 None 表示不启用监控。
    """

