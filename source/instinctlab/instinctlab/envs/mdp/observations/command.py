from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.envs import ManagerBasedEnv

if TYPE_CHECKING:
    from instinctlab.envs.mdp import ShadowingCommandBase


def command_mask(
    env: ManagerBasedEnv,
    command_name: str,
):
    """
    Args:
        command_name: the name of the command in the env.
    """
    # 从 command_manager 中取出指定 command term，并返回它的 mask。
    # mask 通常表示哪些参考/命令维度当前有效，转成 float 后可直接作为 policy/critic observation。
    command: ShadowingCommandBase = env.command_manager.get_term(command_name)
    return command.mask.to(torch.float32)
