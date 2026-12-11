"""Package containing task implementations for various robotic environments."""

# 中文导读：tasks 包入口会自动导入各任务配置，从而把 locomotion、parkour、shadowing 等 Gym 环境注册到系统中。

import os
import toml

from isaaclab_tasks.utils import import_packages

##
# Register Gym environments.
##


# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)
