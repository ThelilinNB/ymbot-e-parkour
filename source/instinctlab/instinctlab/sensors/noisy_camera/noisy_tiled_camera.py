"""带噪声相机传感器模块，在 IsaacLab 相机输出基础上加入深度/外参等扰动。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
