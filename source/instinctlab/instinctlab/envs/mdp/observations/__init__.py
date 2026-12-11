# InstinctLab 自定义 observation 入口。
# parkour.mdp 会先导入 Isaac Lab 通用观测函数，再导入这里的扩展函数；
# 因此 task 配置里的 mdp.xxx 可能来自 Isaac Lab，也可能来自下面这些本地模块。
from .body import *
from .command import *
from .expanded import *
from .exteroception import *
from .motion_reference import *
from .reference_as_state import *
from .reference_masked_proprioception import *
