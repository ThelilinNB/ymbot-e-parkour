"""
Python module serving as a project/extension template.
InstinctLab 项目的顶层初始化模块，作为 Isaac Lab 扩展的入口点。
"""

import isaaclab.utils.math as _math_utils

# 兼容性补丁：如果旧版 isaaclab 中没有 quat_apply_inverse，
# 则用功能等价的 quat_rotate_inverse 来替代
if not hasattr(_math_utils, "quat_apply_inverse"):
    _math_utils.quat_apply_inverse = _math_utils.quat_rotate_inverse

# 注册所有 Gym 环境（包含 parkour、shadowing 等任务）
from .tasks import *

