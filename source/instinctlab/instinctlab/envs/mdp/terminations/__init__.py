"""终止条件导出模块。

这里把通用终止条件和 motion reference 跟踪相关终止条件统一导出，方便任务
配置文件通过 ``instinctlab.envs.mdp.terminations`` 一次性引用。
"""

from .general import *
from .motion_reference import *
