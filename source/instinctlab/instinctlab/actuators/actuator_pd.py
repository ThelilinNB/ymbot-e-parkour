"""
PD（比例-微分）执行器实现模块。
实现基于 PD 控制的关节执行器，用于模拟真实机器人的伺服电机。
PD 控制公式：torque = Kp * (q_des - q) + Kd * (dq_des - dq)
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass
    # 注意：RandomizePDActuator 与 mdp.randomize_actuator_gains 事件功能有重复，请注意区分。
