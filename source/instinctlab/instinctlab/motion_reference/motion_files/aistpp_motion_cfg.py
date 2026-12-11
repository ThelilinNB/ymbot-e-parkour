from __future__ import annotations

from isaaclab.utils import configclass

from .aistpp_motion import AistppMotion
from .amass_motion_cfg import AmassMotionCfg


@configclass
class AistppMotionCfg(AmassMotionCfg):
    """AIST++ motion 文件配置。

    继承 AMASS 配置项，只把 class_type 指向 AistppMotion。
    """

    # 使用 AistppMotion loader 读取 joblib 格式 AIST++ 数据。
    class_type: type = AistppMotion
