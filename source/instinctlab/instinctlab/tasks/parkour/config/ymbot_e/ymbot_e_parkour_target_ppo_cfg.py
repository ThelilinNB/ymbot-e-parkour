"""Parkour 任务配置与 MDP 组件模块，组织越障任务的环境、奖励、终止和训练配置。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

import copy

from isaaclab.envs import ViewerCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import instinctlab.tasks.parkour.mdp as mdp
from instinctlab.assets.ymbot_e import (
    YMBOT_E_12DOF_CFG,
    YMBOT_E_12DOF_JOINT_NAMES,
    YMBOT_E_ANKLE_PITCH_ACTION_MAX,
    YMBOT_E_ANKLE_PITCH_ACTION_MIN,
    YMBOT_E_ANKLE_PITCH_PROXIMITY_MARGIN_RAD,
    YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD,
    YMBOT_E_ANKLE_PITCH_TERMINATION_LIMIT_RAD,
    YMBOT_E_ANKLE_ROLL_ACTION_MAX,
    YMBOT_E_ANKLE_ROLL_ACTION_MIN,
    YMBOT_E_ANKLE_ROLL_PROXIMITY_MARGIN_RAD,
    YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD,
    YMBOT_E_ANKLE_ROLL_TERMINATION_LIMIT_RAD,
    YMBOT_E_KNEE_ACTION_MAX,
    YMBOT_E_KNEE_ACTION_MIN,
    YMBOT_E_KNEE_TARGET_LIMIT_RAD,
    YMBOT_E_KNEE_TERMINATION_LIMIT_RAD,
    ymbot_e_12dof_action_scale,
)
from instinctlab.tasks.parkour.config.parkour_env_cfg import (
    ROUGH_TERRAINS_CFG,
    ActionsCfg,
    ParkourRewards,
    ParkourEnvCfg,
    RewardsCfg,
    TerminationsCfg,
)


def _configure_stair_terrain_for_ymbot_e(terrain_cfg):
    """内部辅助函数 `_configure_stair_terrain_for_ymbot_e`，用于拆分 parkour 主流程中的局部计算步骤。"""
    # 根据 YmbotE 尺寸设置台阶高度。
    stair_height_ranges = {
        "pyramid_stairs": (0.05, 0.16),
        "pyramid_stairs_inv": (0.05, 0.16),
        "pyramid_stairs_high": (0.08, 0.18),
        "pyramid_stairs_inv_high": (0.08, 0.18),
    }
    for name, height_range in stair_height_ranges.items():
        if name in terrain_cfg.sub_terrains:
            # 只覆盖存在的地形项，方便不同 terrain_cfg 复用这个函数。
            terrain_cfg.sub_terrains[name].step_height_range = height_range


def _configure_stair_commands_for_ymbot_e(command_cfg):
    """内部辅助函数 `_configure_stair_commands_for_ymbot_e`，用于拆分 parkour 主流程中的局部计算步骤。"""
    # Keep command lookup consistent with the YmbotE target terrain pool.
    command_cfg.velocity_ranges.pop("hf_pyramid_slope_inv", None)
    # 台阶类地形对 YmbotE 使用更低的前进速度，给摆腿和抬脚留出时间。
    stair_velocity_ranges = {
        "pyramid_stairs": (0.35, 0.55),
        "pyramid_stairs_inv": (0.35, 0.55),
        "pyramid_stairs_high": (0.35, 0.45),
        "pyramid_stairs_inv_high": (0.35, 0.45),
    }
    for name, lin_vel_x in stair_velocity_ranges.items():
        if name in command_cfg.velocity_ranges:
            # 只改 x 方向速度范围，保持 y 和 yaw 的设置来自基础 parkour 配置。
            command_cfg.velocity_ranges[name]["lin_vel_x"] = lin_vel_x


def _configure_target_multiterrain_for_ymbot_e(terrain_cfg):
    """Favor the target obstacle set and exclude the unsafe continuous slope.

    FlashSAC learned a flat-ground survival policy while the aggregate terrain
    level kept increasing.  Keep the terrain mix explicit so the removed slope
    capacity is spent on stairs instead of silently being normalized across all
    remaining terrain types by ``TerrainGenerator``.
    """
    terrain_cfg.sub_terrains.pop("hf_pyramid_slope_inv", None)

    # With 20 training columns this produces exactly 1 rough, 1 standing,
    # 2 gap, 12 stair and 4 obstacle columns.  The 10-column play task shows
    # one rough, one gap, six stair and two obstacle environments.
    proportions = {
        "perlin_rough": 0.05,
        "perlin_rough_stand": 0.05,
        "square_gaps": 0.10,
        "pyramid_stairs": 0.15,
        "pyramid_stairs_high": 0.15,
        "pyramid_stairs_inv": 0.15,
        "pyramid_stairs_inv_high": 0.15,
        "boxes": 0.10,
        "mesh_boxes": 0.10,
    }
    missing = set(proportions).difference(terrain_cfg.sub_terrains)
    if missing:
        raise KeyError(f"YmbotE target terrain configuration is missing: {sorted(missing)}")
    for name, proportion in proportions.items():
        terrain_cfg.sub_terrains[name].proportion = proportion


# 训练地形：从通用 rough terrain 深拷贝后，按 YmbotE 尺寸调整台阶高度。
YMBOT_E_ROUGH_TERRAINS_CFG = copy.deepcopy(ROUGH_TERRAINS_CFG)
_configure_stair_terrain_for_ymbot_e(YMBOT_E_ROUGH_TERRAINS_CFG)
_configure_target_multiterrain_for_ymbot_e(YMBOT_E_ROUGH_TERRAINS_CFG)

# Play 地形：同样使用 YmbotE 调整后的地形，但关闭墙，方便回放观察策略行为。
ROUGH_TERRAINS_CFG_PLAY = copy.deepcopy(YMBOT_E_ROUGH_TERRAINS_CFG)
for sub_terrain_cfg in ROUGH_TERRAINS_CFG_PLAY.sub_terrains.values():
    sub_terrain_cfg.wall_prob = [0.0, 0.0, 0.0, 0.0]


@configclass
class YmbotEActionsCfg(ActionsCfg):
    # 12 维 policy action 被解释成 12 个关节的位置目标，而不是直接力矩。
    # 目标角公式近似为：q_des = q_default + action * ymbot_e_12dof_action_scale。
    """YmbotEActionsCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        # preserve_order=True 时，action[0:12] 会严格对应 YMBOT_E_12DOF_JOINT_NAMES 的顺序。
        joint_names=YMBOT_E_12DOF_JOINT_NAMES,
        scale=ymbot_e_12dof_action_scale,
        use_default_offset=True,
        preserve_order=True,
        # JointPositionActionCfg 在 scale 和 default offset 之后裁剪，因此这里
        # 直接使用目标关节角（rad），并给 PD 动态超调保留机械限位余量。
        clip={
            ".*_knee_joint": (
                -YMBOT_E_KNEE_TARGET_LIMIT_RAD,
                YMBOT_E_KNEE_TARGET_LIMIT_RAD,
            ),
            ".*_ankle_pitch_joint": (
                -YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD,
                YMBOT_E_ANKLE_PITCH_TARGET_LIMIT_RAD,
            ),
            ".*_ankle_roll_joint": (
                -YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD,
                YMBOT_E_ANKLE_ROLL_TARGET_LIMIT_RAD,
            ),
        },
    )


@configclass
class YmbotERewards(ParkourRewards):
    """YmbotE-specific rewards that keep the knee flexion planes facing forward."""

    # The URDF places hip yaw upstream of the knee's Y-axis hinge. Large hip-yaw
    # angles therefore rotate the whole knee flexion plane away from the pelvis
    # heading even when both feet remain on their correct sides. Penalize that
    # shortcut independently from hip roll, which is still needed for balance.
    hip_yaw_alignment = RewTerm(
        func=mdp.joint_deviation_square,
        weight=-4.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_hip_yaw_joint"],
            ),
        },
    )

    # 全关节 dof_pos_limits 仍然保留；膝关节额外加强，使实际角度超过
    # 0.9 * 110 = 99 度后迅速产生代价，防止策略长期贴着机械边界用力。
    knee_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-5.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_knee_joint"],
            ),
        },
    )

    ankle_pitch_pos_limits = RewTerm(
        func=mdp.joint_pos_manual_limit_proximity_l2,
        weight=-5.0,
        params={
            "bounds": (
                -YMBOT_E_ANKLE_PITCH_TERMINATION_LIMIT_RAD,
                YMBOT_E_ANKLE_PITCH_TERMINATION_LIMIT_RAD,
            ),
            "activation_margin": YMBOT_E_ANKLE_PITCH_PROXIMITY_MARGIN_RAD,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_ankle_pitch_joint"],
            ),
        },
    )

    ankle_roll_pos_limits = RewTerm(
        func=mdp.joint_pos_manual_limit_proximity_l2,
        weight=-5.0,
        params={
            "bounds": (
                -YMBOT_E_ANKLE_ROLL_TERMINATION_LIMIT_RAD,
                YMBOT_E_ANKLE_ROLL_TERMINATION_LIMIT_RAD,
            ),
            "activation_margin": YMBOT_E_ANKLE_ROLL_PROXIMITY_MARGIN_RAD,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_ankle_roll_joint"],
            ),
        },
    )

    # The action manager stores the raw Gaussian sample before JointPositionAction
    # turns it into q_des and clips the target.  Penalizing that raw value keeps
    # the actor mean/std inside the deployable interval instead of letting a
    # hidden, saturated MoE output drift while the robot sees a constant target.
    # Beyond an excess of 2.0 the penalty changes from quadratic to linear, so
    # extreme legacy outputs remain distinguishable without a squared blow-up.
    knee_action_bounds = RewTerm(
        func=mdp.action_bounds_l2,
        weight=-0.5,
        params={
            "action_indices": [3, 9],
            "lower_bound": YMBOT_E_KNEE_ACTION_MIN,
            "upper_bound": YMBOT_E_KNEE_ACTION_MAX,
            "linear_threshold": 2.0,
        },
    )

    ankle_pitch_action_bounds = RewTerm(
        func=mdp.action_bounds_l2,
        weight=-0.5,
        params={
            "action_indices": [4, 10],
            "lower_bound": YMBOT_E_ANKLE_PITCH_ACTION_MIN,
            "upper_bound": YMBOT_E_ANKLE_PITCH_ACTION_MAX,
            "linear_threshold": 2.0,
        },
    )

    ankle_roll_action_bounds = RewTerm(
        func=mdp.action_bounds_l2,
        weight=-0.5,
        params={
            "action_indices": [5, 11],
            "lower_bound": YMBOT_E_ANKLE_ROLL_ACTION_MIN,
            "upper_bound": YMBOT_E_ANKLE_ROLL_ACTION_MAX,
            "linear_threshold": 2.0,
        },
    )

    # 零速度命令时让两个 ankle roll 回到显式默认值 0。移动命令下该项为零，
    # 不会阻止机器人用脚踝横滚维持左右平衡。
    ankle_roll_center_when_standing = RewTerm(
        func=mdp.joint_deviation_when_standing_l2,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "vel_threshold": 0.15,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_ankle_roll_joint"],
            ),
        },
    )

    # 直接约束 PPO 的左右 ankle-roll 原始输出，避免切入 RL 的第一帧
    # 在实际关节尚未来得及产生偏差时就给出明显的横滚目标。
    ankle_roll_action_center_when_standing = RewTerm(
        func=mdp.selected_action_l2_when_standing,
        weight=-0.5,
        params={
            "action_indices": [5, 11],
            "command_name": "base_velocity",
            "vel_threshold": 0.15,
        },
    )


@configclass
class YmbotERewardsCfg(RewardsCfg):
    """Reward groups used by the YmbotE target parkour task."""

    rewards: YmbotERewards = YmbotERewards()


@configclass
class YmbotETerminationsCfg(TerminationsCfg):
    """Terminate before protected leg joints can reach a physical hard stop."""

    knee_position_limit = DoneTerm(
        func=mdp.joint_pos_out_of_manual_limit,
        params={
            "bounds": (
                -YMBOT_E_KNEE_TERMINATION_LIMIT_RAD,
                YMBOT_E_KNEE_TERMINATION_LIMIT_RAD,
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_knee_joint"],
            ),
        },
    )

    ankle_pitch_position_limit = DoneTerm(
        func=mdp.joint_pos_out_of_manual_limit,
        params={
            "bounds": (
                -YMBOT_E_ANKLE_PITCH_TERMINATION_LIMIT_RAD,
                YMBOT_E_ANKLE_PITCH_TERMINATION_LIMIT_RAD,
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_ankle_pitch_joint"],
            ),
        },
    )

    ankle_roll_position_limit = DoneTerm(
        func=mdp.joint_pos_out_of_manual_limit,
        params={
            "bounds": (
                -YMBOT_E_ANKLE_ROLL_TERMINATION_LIMIT_RAD,
                YMBOT_E_ANKLE_ROLL_TERMINATION_LIMIT_RAD,
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_ankle_roll_joint"],
            ),
        },
    )


@configclass
class YmbotEParkourRoughEnvCfg(ParkourEnvCfg):
    """YmbotEParkourRoughEnvCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    actions: YmbotEActionsCfg = YmbotEActionsCfg()
    rewards: YmbotERewardsCfg = YmbotERewardsCfg()
    terminations: YmbotETerminationsCfg = YmbotETerminationsCfg()

    def __post_init__(self):
        """配置对象构造后的二次初始化入口，通常在这里覆盖父类默认场景、事件、奖励或训练参数。"""
        super().__post_init__()
        # 使用 YmbotE 12DoF 机器人资产，并替换通用 ParkourEnvCfg 中的默认机器人。
        self.scene.terrain.terrain_generator = YMBOT_E_ROUGH_TERRAINS_CFG
        _configure_stair_commands_for_ymbot_e(self.commands.base_velocity)
        self.scene.robot = YMBOT_E_12DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 相机挂在 torso_link 上；policy 的 depth_image 就来自这个传感器。
        self.scene.camera.prim_path = "{ENV_REGEX_NS}/Robot/torso_link"
        self.scene.camera.offset.pos = (0.0807988662332928, 0.01, 0.1178029937970051)
        self.scene.camera.offset.rot = (0.8869950945007488, 0.0052839859131982, 0.4617404201981222, -0.0027506689619906)
        # YmbotE 这个 PPO parkour 分支不使用 AMP/motion reference，所以相关 scene/obs 关闭。
        self.scene.motion_reference = None
        self.observations.amp_policy = None
        self.observations.amp_reference = None
        # 左右脚底高度扫描器，用于地形/落脚相关奖励，不直接进入当前 policy obs。
        self.scene.left_height_scanner.offset.pos = (0.015, 0.0, 20.0)
        self.scene.left_height_scanner.pattern_cfg.resolution = 0.05
        self.scene.left_height_scanner.pattern_cfg.size = [0.20, 0.08]
        self.scene.right_height_scanner.offset.pos = (0.015, 0.0, 20.0)
        self.scene.right_height_scanner.pattern_cfg.resolution = 0.05
        self.scene.right_height_scanner.pattern_cfg.size = [0.20, 0.08]
        self.scene.leg_volume_points.points_generator.x_min = -0.095
        self.scene.leg_volume_points.points_generator.x_max = 0.125
        self.scene.leg_volume_points.points_generator.y_min = -0.04
        self.scene.leg_volume_points.points_generator.y_max = 0.04
        self.scene.leg_volume_points.points_generator.z_min = -0.05
        self.scene.leg_volume_points.points_generator.z_max = -0.03
        # 纯视觉策略只从 depth_image 学地形；几何传感器只用于训练期奖励/辅助监督，不进入 policy obs。
        # Ablation: keep the SRU+PIE architecture but restore the old successful reward shape.
        self.rewards.rewards.is_alive.weight = 0.5
        self.rewards.rewards.dont_wait.weight = -2.0
        self.rewards.rewards.dont_wait.params["command_threshold"] = 0.12
        self.rewards.rewards.feet_air_time.weight = 1.0
        self.rewards.rewards.feet_air_time.params["max_reward"] = 0.35
        self.rewards.rewards.swing_foot_clearance.weight = 2.5
        self.rewards.rewards.swing_foot_clearance.params["target_height"] = 0.16
        self.rewards.rewards.swing_foot_clearance.params["std"] = 0.08
        self.rewards.rewards.adaptive_uphill_swing_clearance.weight = 2.0
        self.rewards.rewards.adaptive_uphill_swing_clearance.params["base_target_height"] = 0.14
        self.rewards.rewards.adaptive_uphill_swing_clearance.params["rise_scale"] = 0.8
        self.rewards.rewards.adaptive_uphill_swing_clearance.params["max_target_height"] = 0.26
        self.rewards.rewards.adaptive_uphill_swing_clearance.params["std"] = 0.10
        self.rewards.rewards.adaptive_uphill_swing_clearance.params["memory_decay"] = 0.995
        self.rewards.rewards.uphill_base_lift.weight = 2.0
        self.rewards.rewards.uphill_base_lift.params["memory_decay"] = 0.995
        self.rewards.rewards.uphill_forward_progress.weight = 3.0
        self.rewards.rewards.uphill_forward_progress.params["memory_decay"] = 0.995
        self.rewards.rewards.uphill_forward_foot_placement.weight = 1.5
        self.rewards.rewards.uphill_forward_foot_placement.params["target_forward"] = 0.32
        self.rewards.rewards.uphill_forward_foot_placement.params["memory_decay"] = 0.995
        self.rewards.rewards.uphill_forward_foothold.weight = 2.5
        self.rewards.rewards.uphill_forward_foothold.params["target_forward"] = 0.32
        self.rewards.rewards.uphill_forward_foothold.params["min_height_gain"] = 0.02
        self.rewards.rewards.uphill_forward_foothold.params["target_height_gain"] = 0.12
        self.rewards.rewards.uphill_forward_foothold.params["memory_decay"] = 0.995
        self.rewards.rewards.uphill_trailing_foot_swing.weight = 1.5
        self.rewards.rewards.uphill_trailing_foot_swing.params["target_forward"] = 0.32
        self.rewards.rewards.uphill_trailing_foot_swing.params["min_height_gain"] = 0.02
        self.rewards.rewards.uphill_trailing_foot_swing.params["target_height_gain"] = 0.12
        self.rewards.rewards.uphill_trailing_foot_swing.params["target_clearance"] = 0.12
        self.rewards.rewards.uphill_trailing_foot_swing.params["memory_decay"] = 0.995
        self.rewards.rewards.uphill_stalled_foothold_penalty.weight = -1.0
        self.rewards.rewards.uphill_stalled_foothold_penalty.params["target_forward"] = 0.32
        self.rewards.rewards.uphill_stalled_foothold_penalty.params["min_height_gain"] = 0.02
        self.rewards.rewards.uphill_stalled_foothold_penalty.params["target_height_gain"] = 0.12
        self.rewards.rewards.uphill_stalled_foothold_penalty.params["memory_decay"] = 0.995
        self.rewards.rewards.stair_up_forward_foothold = None
        self.rewards.rewards.stair_down_forward_foothold = None
        self.rewards.rewards.uphill_backward_swing_penalty.weight = -2.0
        self.rewards.rewards.uphill_backward_swing_penalty.params["memory_decay"] = 0.995
        self.rewards.rewards.step_length.weight = 0.0
        self.rewards.rewards.step_length.params["min_length"] = 0.16
        self.rewards.rewards.step_length.params["max_length"] = 0.40
        self.rewards.rewards.feet_slide.weight = -0.8
        self.rewards.rewards.feet_slide.params["threshold"] = 0.5
        self.rewards.rewards.feet_slide.params["ang_vel_penalty"] = True
        # Keep the old hip-roll regularization, but let the dedicated
        # hip_yaw_alignment term control the knee flexion-plane direction.
        # This avoids over-constraining the lateral hip motion needed to balance
        # while climbing stairs.
        self.rewards.rewards.joint_deviation_hip.params["asset_cfg"].joint_names = [".*_hip_roll_joint"]
        self.rewards.rewards.joint_deviation_hip.weight = -0.8
        self.rewards.rewards.ang_vel_xy_l2.weight = -0.2
        self.rewards.rewards.action_rate_l2.weight = -0.03
        self.rewards.rewards.feet_flat_ori.weight = -0.8
        self.rewards.rewards.flat_orientation_l2.weight = -3.0
        self.rewards.rewards.pelvis_orientation_l2.weight = -3.0
        self.rewards.rewards.feet_at_plane.params["height_offset"] = 0.04
        self.rewards.rewards.feet_close_xy.weight = 1.0
        self.rewards.rewards.feet_close_xy.params["threshold"] = 0.22
        self.rewards.rewards.feet_lateral_distance.weight = 0.6
        self.rewards.rewards.feet_lateral_distance.params["target_width"] = 0.30
        self.rewards.rewards.feet_lateral_distance.params["std"] = 0.08
        self.rewards.rewards.feet_crossing.weight = -1.0
        self.rewards.rewards.feet_crossing.params["min_side_distance"] = 0.04
        self.rewards.rewards.base_height_relative.weight = -1.0
        self.rewards.rewards.base_height_relative.params["target_height"] = 0.58
        self.rewards.rewards.feet_contact_without_command.weight = -1.0
        # YmbotE 没有需要冻结的上半身自由度，因此关闭 freeze_upper_body。
        self.rewards.rewards.freeze_upper_body = None
        # 终止条件也按 YmbotE link 名称/高度重设。
        self.terminations.base_contact.params["sensor_cfg"].body_names = "pelvis"
        self.terminations.root_height.params["minimum_height"] = 0.38


@configclass
class YmbotEParkourRoughEnvCfg_PLAY(YmbotEParkourRoughEnvCfg):
    """YmbotEParkourRoughEnvCfg_PLAY 类，封装 parkour 任务中的一组相关状态和操作。"""
    def __post_init__(self):
        """配置对象构造后的二次初始化入口，通常在这里覆盖父类默认场景、事件、奖励或训练参数。"""
        super().__post_init__()
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG_PLAY
        self.scene.num_envs = 10
        self.viewer = ViewerCfg(
            eye=[4.0, 0.75, 1.0],
            lookat=[0.0, 0.75, 0.0],
            origin_type="asset_root",
            asset_name="robot",
        )
        self.scene.env_spacing = 2.5
        self.episode_length_s = 10
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.num_cols = 10
        self.scene.leg_volume_points.debug_vis = True
        self.commands.base_velocity.debug_vis = True
        self.events.physics_material = None
        # play 模式关闭 reset 关节随机扰动，便于稳定复现实验回放。
        if self.events.reset_robot_joints is not None:
            self.events.reset_robot_joints.params = {
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
            }


@configclass
class YmbotEParkourEnvCfg(YmbotEParkourRoughEnvCfg):
    """YmbotEParkourEnvCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    pass


@configclass
class YmbotEParkourEnvCfg_PLAY(YmbotEParkourRoughEnvCfg_PLAY):
    """YmbotEParkourEnvCfg_PLAY 类，封装 parkour 任务中的一组相关状态和操作。"""
    pass
