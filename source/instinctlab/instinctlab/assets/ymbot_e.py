import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

__file_dir__ = os.path.dirname(os.path.realpath(__file__))

YMBOT_E_12DOF_JOINT_NAMES = [
    # policy 输出的 12 维 action 会按这个顺序映射到关节；前 6 个左腿，后 6 个右腿。
    # ".*" 是正则前缀，用来兼容 Isaac 场景里可能带命名空间的关节名。
    ".*left_hip_pitch_joint",
    ".*left_hip_roll_joint",
    ".*left_hip_yaw_joint",
    ".*left_knee_joint",
    ".*left_ankle_pitch_joint",
    ".*left_ankle_roll_joint",
    ".*right_hip_pitch_joint",
    ".*right_hip_roll_joint",
    ".*right_hip_yaw_joint",
    ".*right_knee_joint",
    ".*right_ankle_pitch_joint",
    ".*right_ankle_roll_joint",
]

ymbot_e_12dof_actuators = {
    "legs": ImplicitActuatorCfg(
        # 隐式 PD 执行器：policy 不直接输出 torque，而是输出关节位置目标 q_des。
        # PhysX 根据 kp*(q_des-q)+kd*(qd_des-qd) 并结合 effort_limit_sim 产生实际力矩。
        joint_names_expr=[
            ".*_hip_pitch_joint",
            ".*_hip_roll_joint",
            ".*_hip_yaw_joint",
            ".*_knee_joint",
        ],
        effort_limit_sim=94.0,
        velocity_limit_sim=15.0,
        stiffness={
            ".*_hip_pitch_joint": 150.0,
            ".*_hip_roll_joint": 60.0,
            ".*_hip_yaw_joint": 100.0,
            ".*_knee_joint": 150.0,
        },
        damping={
            ".*_hip_pitch_joint": 15.0,
            ".*_hip_roll_joint": 10.0,
            ".*_hip_yaw_joint": 10.0,
            ".*_knee_joint": 15.0,
        },
        # armature 是关节侧附加转动惯量，会影响关节动态响应。
        armature={
            ".*_hip_pitch_joint": 0.0486,
            ".*_hip_roll_joint": 0.0486,
            ".*_hip_yaw_joint": 0.03875,
            ".*_knee_joint": 0.06984,
        },
    ),
    "feet": ImplicitActuatorCfg(
        # 脚踝单独一组，刚度/阻尼比髋膝小，动作会更软。
        joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
        effort_limit_sim=72.0,
        velocity_limit_sim=16.0,
        stiffness=20.0,
        # 2.0 在目标角裁剪后仍会产生足以跨过 2 度安全带的动态超调；
        # 适度提高阻尼，避免用更接近机械硬限位的 termination 来掩盖问题。
        damping=3.0,
        armature=0.023328,
    ),
}

# action 到目标关节角的缩放：q_des = q_default + action * 0.5
ymbot_e_12dof_action_scale = 0.5

# 真机关节机械硬限位。训练时不应把硬限位直接当作可用目标：
# 位置目标、episode 终止、机械硬限位由内向外形成三层安全区，给 PD 动态超调留出余量。
YMBOT_E_KNEE_HARD_LIMIT_RAD = math.radians(110.0)
YMBOT_E_KNEE_TARGET_LIMIT_RAD = math.radians(100.0)
YMBOT_E_KNEE_TERMINATION_LIMIT_RAD = math.radians(105.0)
YMBOT_E_DEFAULT_KNEE_POS_RAD = 0.3

YMBOT_E_ANKLE_PITCH_HARD_LIMIT_RAD = math.radians(30.0)
# 给位置目标到 episode termination 留出 5 度动态余量。旧的 27/29 度
# 仅有 2 度余量，10k FlashSAC run 中约三分之一 episode 因此终止。
YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD = math.radians(24.0)
YMBOT_E_ANKLE_PITCH_TERMINATION_LIMIT_RAD = math.radians(29.0)
YMBOT_E_ANKLE_PITCH_PROXIMITY_MARGIN_RAD = math.radians(8.0)
YMBOT_E_DEFAULT_ANKLE_PITCH_POS_RAD = -0.2

YMBOT_E_ANKLE_ROLL_HARD_LIMIT_RAD = math.radians(15.0)
YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD = math.radians(9.0)
YMBOT_E_ANKLE_ROLL_TERMINATION_LIMIT_RAD = math.radians(14.0)
YMBOT_E_ANKLE_ROLL_PROXIMITY_MARGIN_RAD = math.radians(6.0)
YMBOT_E_DEFAULT_ANKLE_ROLL_POS_RAD = 0.0

# PPO/ONNX 输出的是 policy action，而不是关节角。以下边界保证
# q_des = q_default + action * scale 始终处于各关节的安全目标区间内。
YMBOT_E_KNEE_ACTION_MIN = (
    -YMBOT_E_KNEE_TARGET_LIMIT_RAD - YMBOT_E_DEFAULT_KNEE_POS_RAD
) / ymbot_e_12dof_action_scale
YMBOT_E_KNEE_ACTION_MAX = (
    YMBOT_E_KNEE_TARGET_LIMIT_RAD - YMBOT_E_DEFAULT_KNEE_POS_RAD
) / ymbot_e_12dof_action_scale
YMBOT_E_ANKLE_PITCH_ACTION_MIN = (
    -YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD - YMBOT_E_DEFAULT_ANKLE_PITCH_POS_RAD
) / ymbot_e_12dof_action_scale
YMBOT_E_ANKLE_PITCH_ACTION_MAX = (
    YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD - YMBOT_E_DEFAULT_ANKLE_PITCH_POS_RAD
) / ymbot_e_12dof_action_scale
YMBOT_E_ANKLE_ROLL_ACTION_MIN = (
    -YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD - YMBOT_E_DEFAULT_ANKLE_ROLL_POS_RAD
) / ymbot_e_12dof_action_scale
YMBOT_E_ANKLE_ROLL_ACTION_MAX = (
    YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD - YMBOT_E_DEFAULT_ANKLE_ROLL_POS_RAD
) / ymbot_e_12dof_action_scale

_rigid_props = sim_utils.RigidBodyPropertiesCfg(
    # 机器人作为自由浮动刚体参与仿真，受重力影响，不额外添加空气阻尼。
    disable_gravity=False,
    retain_accelerations=False,
    linear_damping=0.0,
    angular_damping=0.0,
    max_linear_velocity=1000.0,
    max_angular_velocity=1000.0,
    max_depenetration_velocity=1.0,
)
_articulation_props = sim_utils.ArticulationRootPropertiesCfg(
    # 关闭自碰撞，减少不稳定接触；下面两个 iteration count 影响约束/接触求解精度。
    enabled_self_collisions=False,
    solver_position_iteration_count=8,
    solver_velocity_iteration_count=4,
)

_ymbot_e_12dof_spawn = sim_utils.UrdfFileCfg(
    # 从 URDF 导入机器人；fix_base=False 表示机器人不是固定底座，可以自由运动。
    asset_path=os.path.join(__file_dir__, "resources/ymbot_e/mjcf/yme_12dof.urdf"),
    fix_base=False,
    merge_fixed_joints=True,
    replace_cylinders_with_capsules=True,
    collider_type="convex_hull",
    self_collision=False,
    activate_contact_sensors=True,
    rigid_props=_rigid_props,
    articulation_props=_articulation_props,
    joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
        # 导入时把 URDF drive 的 PD 置零，实际 PD 参数由上面的 ImplicitActuatorCfg 接管。
        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
    ),
)

YMBOT_E_12DOF_CFG = ArticulationCfg(
    spawn=_ymbot_e_12dof_spawn,
    init_state=ArticulationCfg.InitialStateCfg(
        # 初始 base 高度和默认关节姿态；joint_pos_rel 观测会用当前角度减去这些默认角度。
        pos=(0.0, 0.0, 0.7),
        joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": YMBOT_E_DEFAULT_KNEE_POS_RAD,
            ".*_ankle_pitch_joint": YMBOT_E_DEFAULT_ANKLE_PITCH_POS_RAD,
            # 显式写出 0，避免资产或导入器默认值变化时让脚踝横滚带着偏角起立。
            ".*_ankle_roll_joint": YMBOT_E_DEFAULT_ANKLE_ROLL_POS_RAD,
        },
        joint_vel={".*": 0.0},
    ),
    # 使用 URDF 关节位置范围的 90% 作为 soft limit，避免训练时太贴近机械极限。
    soft_joint_pos_limit_factor=0.9,
    actuators=ymbot_e_12dof_actuators,
)

YMBOT_E_12DOF_LINKS = [
    # link 是刚体名，不是关节名；常用于接触、奖励、终止条件和传感器挂载。
    "pelvis",
    "torso_link",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
]
