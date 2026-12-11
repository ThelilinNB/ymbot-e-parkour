"""运动参考数据读取与管理模块。

这个包负责把离线动作文件或在线生成器变成训练时可直接使用的参考状态：
- ``MotionBuffer``：类似 PyTorch Dataset，负责从某类数据源采样动作片段。
- ``MotionReferenceManager``：作为 IsaacLab sensor/manager，统一调度多个 buffer。
- ``MotionReferenceData``：保存未来若干帧参考数据的批量张量。
- ``MotionReferenceState``：保存 reset 时需要写入机器人的初始参考状态。

FAQ:
    - How to use this module in AMP/WASABI implementation?
        * Use the motion reference to build discriminator observation and feed to the algorithm
        * Use the discriminator observation and discriminator (in algo) to label the discrimintaor
        reward.
"""

from .motion_reference_cfg import MotionReferenceManagerCfg, NoCollisionPropertiesCfg
from .motion_reference_data import MotionReferenceData, MotionReferenceState, MotionSequence
from .motion_reference_manager import MotionReferenceManager
