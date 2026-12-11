"""分组 RayCaster 传感器模块，用于在多环境/多 mesh 场景中按环境分组做射线检测。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

import omni.physics.tensors.impl.api as physx
from isaacsim.core.prims import XFormPrim

from isaaclab.utils.math import convert_quat


def obtain_world_pose_from_view(view, env_ids):
    if isinstance(view, XFormPrim):
        return view.get_world_poses(env_ids)
    if isinstance(view, physx.ArticulationView):
        pos_w, quat_w = view.get_root_transforms()[env_ids].split([3, 4], dim=-1)
        return pos_w, convert_quat(quat_w, to="wxyz")
    if isinstance(view, physx.RigidBodyView):
        pos_w, quat_w = view.get_transforms()[env_ids].split([3, 4], dim=-1)
        return pos_w, convert_quat(quat_w, to="wxyz")
    raise RuntimeError(f"Unsupported view type: {type(view)}")
