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
