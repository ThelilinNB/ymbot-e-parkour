"""
执行器（Actuator）配置模块。
定义机器人关节执行器的参数化数据类，用于驱动机器人关节运动。
"""

import torch
from collections.abc import Iterable
from dataclasses import MISSING  # 表示必填字段，未赋值时会报错
from typing import Literal
