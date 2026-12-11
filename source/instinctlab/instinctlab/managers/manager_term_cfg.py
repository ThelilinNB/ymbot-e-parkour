"""各管理器的配置数据类定义。

提供 MultiRewardCfg（多奖励组配置基类）和 DummyRewardCfg（占位符配置）。
"""

from __future__ import annotations

import torch
from collections.abc import Callable
from dataclasses import MISSING  # 标记必填字段
from typing import TYPE_CHECKING, Any

from isaaclab.utils import configclass


@configclass
class MultiRewardCfg:
    """多奖励组配置基类。

    继承此类来定义自己的奖励分组，MultiRewardManager 会自动识别每个组。
    每个子组的属性应为 RewardTermCfg 实例，或特殊字段如 combine_method、clip_range。
    """

    pass


@configclass
class DummyRewardCfg:
    """占位奖励配置。

    当 MultiRewardCfg 被使用时，父类的 rewards 字段需要一个兼容的配置对象，
    本类作为临时占位符使用，不包含任何实际奖励项。
    """

    pass

