"""Parkour 任务配置与 MDP 组件模块，组织越障任务的环境、奖励、终止和训练配置。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

import math
import os
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.terrains import FlatPatchSamplingCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import instinctlab.envs.mdp as instinct_mdp
import instinctlab.tasks.parkour.mdp as mdp
import instinctlab.terrains as terrain_gen
from instinctlab.assets.ymbot_e import ymbot_e_12dof_action_scale
from instinctlab.managers import MultiRewardCfg
from instinctlab.motion_reference import MotionReferenceManagerCfg
from instinctlab.sensors.noisy_camera.noisy_raycaster_camera_cfg import NoisyRayCasterCameraCfg
from instinctlab.sensors.volume_points import Grid3dPointsGeneratorCfg, VolumePointsCfg
from instinctlab.terrains import GreedyconcatEdgeCylinderCfg, TerrainImporterCfg
from instinctlab.utils.noise import (
    CropAndResizeCfg,
    DepthArtifactNoiseCfg,
    DepthNormalizationCfg,
    GaussianBlurNoiseCfg,
    RandomGaussianNoiseCfg,
    RangeBasedGaussianNoiseCfg,
)

__file_dir__ = os.path.dirname(os.path.realpath(__file__))

##
# Scene definition
##
ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=0,
    size=(8.0, 8.0),
    border_width=3,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=1.0,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "perlin_rough": terrain_gen.PerlinPlaneTerrainCfg(
            proportion=0.05,
            noise_scale=[0.0, 0.1],
            noise_frequency=20,
            fractal_octaves=2,
            fractal_lacunarity=2.0,
            fractal_gain=0.25,
            centering=True,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50, patch_radius=[0.05, 0.10, 0.15, 0.20], max_height_diff=0.05
                ),
            },
        ),
        "perlin_rough_stand": terrain_gen.PerlinPlaneTerrainCfg(
            proportion=0.05,
            noise_scale=[0.0, 0.1],
            noise_frequency=20,
            fractal_octaves=2,
            fractal_lacunarity=2.0,
            fractal_gain=0.25,
            centering=True,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50, patch_radius=[0.05, 0.10, 0.15, 0.20], max_height_diff=0.05
                ),
            },
        ),
        "square_gaps": terrain_gen.PerlinSquareGapTerrainCfg(
            proportion=0.10,
            gap_distance_range=(0.1, 0.7),
            gap_depth=(0.4, 0.6),
            platform_width=2.5,
            border_width=1.0,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50,
                    patch_radius=[0.05, 0.10, 0.15, 0.20],
                    max_height_diff=0.05,
                    x_range=(3.7, 3.7),
                    y_range=(-0.0, 0.0),
                ),
            },
        ),
        "pyramid_stairs": terrain_gen.PerlinPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=2.5,
            border_width=1.0,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            perlin_cfg=terrain_gen.PerlinPlaneTerrainCfg(
                noise_scale=0.05,
                noise_frequency=20,
                fractal_octaves=2,
                fractal_lacunarity=2.0,
                fractal_gain=0.25,
                centering=True,
            ),
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50,
                    patch_radius=[0.05, 0.10, 0.15, 0.20],
                    max_height_diff=0.05,
                    x_range=(3.7, 3.7),
                    y_range=(-0.0, 0.0),
                ),
            },
        ),
        "pyramid_stairs_high": terrain_gen.PerlinPyramidStairsTerrainCfg(
            proportion=0.10,
            step_height_range=(0.05, 0.45),
            step_width=1.5,
            platform_width=4.0,
            border_width=1.0,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            perlin_cfg=terrain_gen.PerlinPlaneTerrainCfg(
                noise_scale=0.05,
                noise_frequency=20,
                fractal_octaves=2,
                fractal_lacunarity=2.0,
                fractal_gain=0.25,
                centering=True,
            ),
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50,
                    patch_radius=[0.05, 0.10, 0.15, 0.20],
                    max_height_diff=0.05,
                    x_range=(3.7, 3.7),
                    y_range=(-0.0, 0.0),
                ),
            },
        ),
        "pyramid_stairs_inv": terrain_gen.PerlinInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=2.5,
            border_width=1.0,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            perlin_cfg=terrain_gen.PerlinPlaneTerrainCfg(
                noise_scale=0.05,
                noise_frequency=20,
                fractal_octaves=2,
                fractal_lacunarity=2.0,
                fractal_gain=0.25,
                centering=True,
            ),
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50,
                    patch_radius=[0.05, 0.10, 0.15, 0.20],
                    max_height_diff=0.05,
                    x_range=(3.7, 3.7),
                    y_range=(-0.0, 0.0),
                ),
            },
        ),
        "pyramid_stairs_inv_high": terrain_gen.PerlinInvertedPyramidStairsTerrainCfg(
            proportion=0.10,
            step_height_range=(0.05, 0.45),
            step_width=1.5,
            platform_width=4.0,
            border_width=1.0,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            perlin_cfg=terrain_gen.PerlinPlaneTerrainCfg(
                noise_scale=0.05,
                noise_frequency=20,
                fractal_octaves=2,
                fractal_lacunarity=2.0,
                fractal_gain=0.25,
                centering=True,
            ),
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50,
                    patch_radius=[0.05, 0.10, 0.15, 0.20],
                    max_height_diff=0.05,
                    x_range=(3.7, 3.7),
                    y_range=(-0.0, 0.0),
                ),
            },
        ),
        "boxes": terrain_gen.PerlinDiscreteObstaclesTerrainCfg(
            proportion=0.10,
            num_obstacles=20,
            obstacle_height_mode="fixed",
            obstacle_width_range=(0.8, 1.5),
            obstacle_height_range=(0.05, 0.45),
            platform_width=1.5,
            border_width=0.0,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            perlin_cfg=terrain_gen.PerlinPlaneTerrainCfg(
                noise_scale=0.05,
                noise_frequency=20,
                fractal_octaves=2,
                fractal_lacunarity=2.0,
                fractal_gain=0.25,
                centering=True,
            ),
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50, patch_radius=[0.05, 0.10, 0.15, 0.20], max_height_diff=0.05
                ),
            },
        ),
        "mesh_boxes": terrain_gen.PerlinMeshRandomMultiBoxTerrainCfg(
            proportion=0.10,
            box_height_mean=[0.1, 0.4],
            box_height_range=0.05,
            box_length_mean=0.4,
            box_length_range=0.1,
            box_width_mean=0.4,
            box_width_range=0.1,
            platform_width=1.5,
            generation_ratio=0.3,
            no_perlin_at_obstacle=True,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(num_patches=50, patch_radius=[0.05, 0.10, 0.15], max_height_diff=0.05),
            },
        ),
        "hf_pyramid_slope_inv": terrain_gen.PerlinInvertedPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, 0.7),
            platform_width=1.5,
            border_width=1.0,
            wall_prob=[0.3, 0.3, 0.3, 0.3],
            wall_height=5.0,
            wall_thickness=0.05,
            perlin_cfg=terrain_gen.PerlinPlaneTerrainCfg(
                noise_scale=0.00,
                noise_frequency=20,
                fractal_octaves=2,
                fractal_lacunarity=2.0,
                fractal_gain=0.25,
                centering=True,
            ),
            flat_patch_sampling={
                "target": FlatPatchSamplingCfg(
                    num_patches=50, patch_radius=[0.05, 0.10, 0.15, 0.20], max_height_diff=0.05
                ),
            },
        ),
    },
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Parkour 场景配置，集中声明地形、机器人、传感器和可视化对象。"""

    # 地形是 parkour 的主训练对象：ROUGH_TERRAINS_CFG 会混合生成台阶、沟壑、箱体和斜坡。
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,
        # 初始最大地形等级，课程学习会在训练过程中继续调整 terrain_levels。
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,  #静摩擦系数
            dynamic_friction=1.0,  ##动摩擦系数
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
        virtual_obstacles={
            # 根据地形边缘生成虚拟圆柱障碍，供 leg_volume_points 判断脚部是否“插进危险边缘”。
            "edges": GreedyconcatEdgeCylinderCfg(
                cylinder_radius=0.05,
                min_points=2,
            ),
        },
    )
    # 机器人配置由具体派生类填入。
    robot: ArticulationCfg = MISSING
    # 左脚附近高度扫描器，用一小段 grid ray 估计脚前方地面高度。
    left_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.04, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.12, size=[0.12, 0.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    # 右脚附近高度扫描器，参数和左脚保持一致。
    right_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.04, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.12, size=[0.12, 0.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    # 接触传感器记录各 link 接触力、air time 等，奖励和终止条件都会用到。
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # 体积点传感器在脚踝附近生成 3D 点云，用于检测与虚拟边缘障碍物的穿透。
    leg_volume_points = VolumePointsCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
        points_generator=Grid3dPointsGeneratorCfg(
            x_min=-0.025,
            x_max=0.12,
            x_num=10,
            y_min=-0.03,
            y_max=0.03,
            y_num=5,
            z_min=-0.04,
            z_max=0.0,
            z_num=2,
        ),
        debug_vis=False,
    )
    # 胸部/头部深度相机，PIE/heightmap 策略通过它感知前方地形。
    camera = NoisyRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        mesh_prim_paths=[
            "/World/ground",
            # NOTE: Don't forget to add the robot links in robot-specific configuration file.
        ],
        pattern_cfg=PinholeCameraPatternCfg(
            focal_length=1.0,
            horizontal_aperture=2 * math.tan(math.radians(89.51) / 2),  # fovx
            vertical_aperture=2 * math.tan(math.radians(58.29) / 2),  # fovy
            width=64,
            height=36,
        ),
        debug_vis=False,
        ray_alignment="base",
        data_types=["distance_to_image_plane"],
        update_period=0.02,
        depth_clipping_behavior="max",
        offset=NoisyRayCasterCameraCfg.OffsetCfg(  # nominal head camera pose
            pos=(
                0.0487988662332928,
                0.01,
                0.4378029937970051,
            ),
            rot=(
                0.9135367613482678,
                0.004363309284746571,
                0.4067366430758002,
                0.0,
            ),
            convention="world",
        ),
        # 深度图噪声/预处理流水线：裁剪、模糊、归一化后再进入策略。
        noise_pipeline={
            "crop_and_resize": CropAndResizeCfg(crop_region=(18, 0, 16, 16)),
            "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
            "depth_normalization": DepthNormalizationCfg(
                depth_range=(0.0, 2.5),
                normalize=True,
                output_range=(0.0, 1.0),
            ),
        },
        # 保存 noised depth 的历史帧，delayed_visualizable_image 会从这里采样延迟图像。
        data_histories={"distance_to_image_plane_noised": 37},
    )
    # 场景天空光，只影响渲染/可视化，不影响物理。
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    # AMP/模仿学习分支使用的参考运动管理器；普通 PPO 分支可保持 MISSING。
    motion_reference: MotionReferenceManagerCfg = MISSING


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""
    # 中文说明：Parkour 观测配置，按 policy/critic 等组组织策略输入。

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""
        # 中文说明：PolicyCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。

        # observation terms (order preserved)
        # 下面声明的顺序就是 policy 输入拼接顺序。history_length=8 且 flatten_history_dim=True 时，
        # 每个向量观测会按“最旧帧 -> 最新帧”展平成 [t-7, ..., t]。
        base_ang_vel = ObsTerm(
            # base 坐标系下的角速度 xyz，单帧 3 维；乘 0.25 后进入 policy。
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            history_length=8,
            flatten_history_dim=True,
            scale=0.25,
        )
        projected_gravity = ObsTerm(
            # 重力方向投影到 base 坐标系，单帧 3 维，用来感知身体姿态/倾斜。
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            history_length=8,
            flatten_history_dim=True,
        )
        velocity_commands = ObsTerm(
            # 速度命令 [vx, vy, yaw_rate]，单帧 3 维。
            func=mdp.generated_commands,
            history_length=8,
            flatten_history_dim=True,
            params={"command_name": "base_velocity"},
            noise=None,
        )
        joint_pos = ObsTerm(
            # 相对默认姿态的关节角：q_current - q_default。YmbotE 12DoF 单帧 12 维。
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), history_length=8, flatten_history_dim=True
        )
        joint_vel = ObsTerm(
            # 相对默认速度的关节速度；默认速度通常为 0，所以基本等于当前关节速度。单帧 12 维。
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-0.5, n_max=0.5),
            scale=0.05,
            history_length=8,
            flatten_history_dim=True,
        )
        # 上一次 policy 输出的 action。YmbotE 是 12 维；历史 8 帧后为 96 维。
        actions = ObsTerm(func=mdp.last_action, history_length=8, flatten_history_dim=True)
        depth_image = ObsTerm(
            # 深度图历史不是 ObservationTermCfg.history_length，而是 delayed_visualizable_image 自己从相机缓存取帧。
            # 当前配置从 noised depth history 中每隔 5 帧取 1 张，共取 8 张，并随机延迟 0~1 帧。
            func=mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 8,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
            noise=None,
        )

        def __post_init__(self):
            """配置对象构造后的二次初始化入口，通常在这里覆盖父类默认场景、事件、奖励或训练参数。"""
            self.enable_corruption = True
            self.concatenate_terms = False

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""
        # 中文说明：CriticCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。

        # observation terms (order preserved)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, history_length=8, flatten_history_dim=True)
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            history_length=8,
            flatten_history_dim=True,
            scale=0.25,
        )
        projected_gravity = ObsTerm(func=mdp.projected_gravity, history_length=8, flatten_history_dim=True)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            history_length=8,
            flatten_history_dim=True,
            params={"command_name": "base_velocity"},
            noise=None,
        )
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, history_length=8, flatten_history_dim=True)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, history_length=8, flatten_history_dim=True)
        actions = ObsTerm(func=mdp.last_action, history_length=8, flatten_history_dim=True)
        depth_image = ObsTerm(
            func=mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 8,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
            noise=None,
        )

        def __post_init__(self):
            """配置对象构造后的二次初始化入口，通常在这里覆盖父类默认场景、事件、奖励或训练参数。"""
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class AmpPolicyStateObsCfg(ObsGroup):
        """AmpPolicyStateObsCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
        concatenate_terms = False
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
            history_length=10,
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            history_length=10,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    preserve_order=True,
                ),
            },
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.05,
            history_length=10,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    preserve_order=True,
                ),
            },
        )
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
            history_length=10,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            history_length=10,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    @configclass
    class AmpReferenceStateObsCfg(ObsGroup):
        """AmpReferenceStateObsCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
        concatenate_terms = False
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity_reference_as_state,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
            },
            history_length=10,
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel_reference_as_state,
            history_length=10,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
            },
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel_reference_as_state,
            scale=0.05,
            history_length=10,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
            },
        )
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel_reference_as_state,
            history_length=10,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
            },
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel_reference_as_state,
            history_length=10,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
            },
        )

    # observation group
    policy: PolicyCfg = PolicyCfg()
    # critic group
    critic: CriticCfg = CriticCfg()
    # AMP training groups
    amp_policy: AmpPolicyStateObsCfg = AmpPolicyStateObsCfg()
    amp_reference: AmpReferenceStateObsCfg = AmpReferenceStateObsCfg()


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""
    # 中文说明：Parkour 动作配置，定义策略输出如何映射到机器人控制目标。

    # 策略输出关节位置目标的“偏移量”。use_default_offset=True 表示 action=0 时目标就是 default_joint_pos。
    # scale 使用 ymbot_e_12dof_action_scale，用来限制策略每步能给出的关节目标幅度。
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=ymbot_e_12dof_action_scale, use_default_offset=True
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""
    # 中文说明：Parkour 命令配置，定义目标速度、目标位姿或平坦落脚点采样方式。

    # PoseVelocityCommand 的核心逻辑是：从地形 flat patch 采目标点，再根据目标点生成 base-frame 速度命令。
    base_velocity = mdp.PoseVelocityCommandCfg(
        asset_name="robot",
        # 每 8~12 秒重采样一次目标点和速度范围。
        resampling_time_range=(8.0, 12.0),
        debug_vis=False,
        # 目标点位移到线速度的比例，数值越大越急着冲向目标。
        velocity_control_stiffness=2.0,
        # 朝向误差到 yaw 角速度的比例。
        heading_control_stiffness=2.0,
        # 一小部分环境采样站立命令，避免策略只会走不会停。
        rel_standing_envs=0.05,
        # 默认速度范围，主要给随机速度地形使用。
        ranges=mdp.PoseVelocityCommandCfg.Ranges(lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)),
        # 指定哪些地形类型走随机速度覆盖逻辑。
        random_velocity_terrain=["perlin_rough_stand"],
        # 不同地形类型用不同速度范围；难度高的障碍用较保守的前进速度。
        velocity_ranges={
            "perlin_rough": {"lin_vel_x": (0.2, 1.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},   # [tuned] 0.45->0.2: 覆盖低速
            "perlin_rough_stand": {"lin_vel_x": (0.0, 0.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (0.0, 0.0)},
            "square_gaps": {"lin_vel_x": (0.3, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},     # [tuned] 0.45->0.3
            "pyramid_stairs": {"lin_vel_x": (0.3, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},  # [tuned] 0.45->0.3
            "pyramid_stairs_high": {"lin_vel_x": (0.3, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},  # [tuned] 0.45->0.3
            "pyramid_stairs_inv": {"lin_vel_x": (0.3, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},   # [tuned] 0.45->0.3
            "pyramid_stairs_inv_high": {
                "lin_vel_x": (0.3, 0.8),                                                                           # [tuned] 0.45->0.3
                "lin_vel_y": (0.0, 0.0),
                "ang_vel_z": (-1.0, 1.0),
            },
            "boxes": {"lin_vel_x": (0.3, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},           # [tuned] 0.45->0.3
            "mesh_boxes": {"lin_vel_x": (0.3, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},      # [tuned] 0.45->0.3
            "hf_pyramid_slope_inv": {"lin_vel_x": (0.3, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},  # [tuned] 0.45->0.3
        },
        # 只允许向前命令，不训练倒退越障。
        only_positive_lin_vel_x=True,
        # 速度小于阈值时会置零；这里为 0 表示不额外过滤。
        lin_vel_threshold=0.0,
        ang_vel_threshold=0.0,
        # 距目标点小于 0.4m 就认为到达，速度命令清零。
        target_dis_threshold=0.4,
    )


@configclass
class ParkourRewards:
    """Reward terms for the MDP."""
    # 中文说明：ParkourRewards 类，封装 parkour 任务中的一组相关状态和操作。

    # 奖励裁剪范围：避免极少数 PhysX 异常状态产生超大正/负奖励，污染整段 PPO rollout。
    # dt=0.02 时，环境最终 reward 会被限制到约 [-2, 2] 的步级尺度。
    clip_range = (-100.0, 100.0)

    # =========================
    # Task rewards：直接推动任务目标的奖励
    # =========================

    # 跟踪 base_velocity 命令中的 xy 平面线速度；std 越小，对速度误差越敏感。
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    # 跟踪 base_velocity 命令中的 yaw 角速度，让机器人能按命令转向。
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    # 对命令中的转向量加惩罚，避免策略过度依赖原地转向或频繁大角速度。
    heading_error = RewTerm(func=mdp.heading_error, weight=-1.0, params={"command_name": "base_velocity"})
    # 有前进命令却原地等待/倒退时惩罚，推动机器人真正往前走。
    dont_wait = RewTerm(func=mdp.dont_wait, weight=-0.5, params={"command_name": "base_velocity"})
    # 存活奖励：每步只要没有终止就给正奖励，鼓励稳定完成 episode。
    is_alive = RewTerm(func=mdp.is_alive, weight=3.0)
    # 静止命令下惩罚偏离默认站姿；offset 给一点容忍区，避免轻微关节偏差也被惩罚。
    stand_still = RewTerm(func=mdp.stand_still, weight=-0.3, params={"command_name": "base_velocity", "offset": 4.0})

    # =========================
    # Regularization rewards：步态、姿态、能耗等正则项
    # =========================

    # 脚部 volume points 穿透虚拟边缘障碍物时惩罚，防止脚插进台阶/沟壑边缘。
    volume_points_penetration = RewTerm(
        func=mdp.volume_points_penetration,
        weight=-4.0,
        params={
            "sensor_cfg": SceneEntityCfg("leg_volume_points"),
        },
    )
    # 双足步态 air time 奖励：移动命令下鼓励有清晰的单支撑/摆动脚阶段。
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            # 只统计脚踝 roll link 的接触和离地时间。
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            # 速度命令低于该阈值时不奖励抬脚，避免站立时乱抬脚。
            "vel_threshold": 0.15,
        },
    )
    # 接触状态下脚底滑动惩罚，减少落脚后继续蹭地。
    feet_slide = RewTerm(
        func=mdp.contact_slide,
        weight=-0.4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            # 接触力超过 threshold 才认为该脚真正接地，再检查滑动。
            "threshold": 1.0,
        },
    )
    # 髋部 yaw/roll 偏离默认姿态惩罚，抑制腿部横摆过大、步态扭曲。
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_square,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    # base 在 roll/pitch 方向的角速度惩罚，让躯干不要左右/前后晃得太厉害。
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    # 腿部关节力矩 L2 惩罚，权重很小，主要用于抑制不必要的大力矩。
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])},
    )
    # 关节加速度惩罚，降低动作抖动和高频振荡。
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.25e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    # 关节速度惩罚，约束整体运动不要过快过猛。
    dof_vel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    # 相邻两步 action 差值惩罚，鼓励策略输出更平滑。
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    # base 姿态偏离水平的惩罚，帮助保持身体整体稳定。
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-3.0)
    # pelvis 单独姿态惩罚，防止骨盆倾斜过大影响腿部摆动和落脚。
    pelvis_orientation_l2 = RewTerm(
        func=mdp.link_orientation, weight=-3.0, params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis")}
    )
    # 接触脚脚底姿态惩罚，鼓励落脚时脚面尽量平，减少脚尖/脚侧着地。
    feet_flat_ori = RewTerm(
        func=mdp.feet_orientation_contact,
        weight=-0.4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    # 接触脚相对脚边 height scanner 的高度惩罚，用来约束脚底不要悬空或过度压入地形。
    feet_at_plane = RewTerm(
        func=mdp.feet_at_plane,
        weight=-0.1,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "height_offset": 0.035,
        },
    )
    # 摆动脚净空奖励：移动时鼓励摆动脚抬到 target_height 附近，避免拖脚擦地。
    # 基础配置中 weight=0.0，派生配置可按需要打开。
    swing_foot_clearance = RewTerm(
        func=mdp.swing_foot_clearance,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            # 左右脚局部 height scanner 提供脚下/脚前局部地形高度。
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            # 期望摆动脚净空高度。
            "target_height": 0.12,
            # 高斯奖励宽度，越小越严格。
            "std": 0.06,
            "vel_threshold": 0.15,
            # 从脚高里额外扣除的地形安全边距。
            "terrain_margin": 0.02,
        },
    )
    # 自适应上坡摆动脚净空：相机看到前方更高地形时，自动提高 target_height。
    adaptive_uphill_swing_clearance = RewTerm(
        func=mdp.adaptive_uphill_swing_clearance,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "camera_sensor_cfg": SceneEntityCfg("camera"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            # 平地基础抬脚高度。
            "base_target_height": 0.13,
            # 前方 rise 对目标抬脚高度的放大比例。
            "rise_scale": 0.75,
            # 抬脚目标上限，避免因为误检高地形导致摆腿过高。
            "max_target_height": 0.28,
            "std": 0.07,
            "vel_threshold": 0.15,
            "terrain_margin": 0.02,
            # 前方高地形的短期记忆衰减，缓解相机边缘盲区。
            "memory_decay": 0.99,
        },
    )
    # 步长奖励：单支撑阶段鼓励左右脚在前后方向有足够分离，减少小碎步。
    step_length = RewTerm(
        func=mdp.step_length_biped,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            # 步长低于 min_length 不奖励，高于 max_length 后奖励饱和。
            "min_length": 0.14,
            "max_length": 0.36,
            "vel_threshold": 0.15,
        },
    )
    # 上坡/上台阶时的身体抬升奖励：前方有高地形时，奖励 root 向上速度。
    uphill_base_lift = RewTerm(
        func=mdp.uphill_base_lift,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "camera_sensor_cfg": SceneEntityCfg("camera"),
            "foot_asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot"),
            "vel_threshold": 0.15,
            # root z 向上速度的归一化上限。
            "max_up_vel": 0.35,
            "memory_decay": 0.99,
        },
    )
    # 上坡/上台阶时的前进奖励：前方有高地形时，鼓励 base-frame x 方向继续推进。
    uphill_forward_progress = RewTerm(
        func=mdp.uphill_forward_progress,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "camera_sensor_cfg": SceneEntityCfg("camera"),
            "foot_asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot"),
            "vel_threshold": 0.15,
            # 前进速度达到该值后奖励饱和。
            "target_forward_vel": 0.45,
            "memory_decay": 0.99,
        },
    )
    # 上坡时摆动脚前伸奖励：前方有高地形时，鼓励空中那只脚伸到身体前方准备落脚。
    uphill_forward_foot_placement = RewTerm(
        func=mdp.uphill_forward_foot_placement,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "camera_sensor_cfg": SceneEntityCfg("camera"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            # 摆动脚前伸小于 min_forward 不奖励，达到 target_forward 后饱和。
            "min_forward": 0.10,
            "target_forward": 0.30,
            "vel_threshold": 0.15,
            "memory_decay": 0.99,
        },
    )
    # 上坡时 foothold 奖励：必须有接触脚既在前方，又比另一只脚更高，表示真的踩上高一级地形。
    uphill_forward_foothold = RewTerm(
        func=mdp.uphill_forward_foothold,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "camera_sensor_cfg": SceneEntityCfg("camera"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "min_forward": 0.08,
            "target_forward": 0.30,
            # 接触脚相对较低脚的高度差低于 min_height_gain 不奖励，达到 target_height_gain 后饱和。
            "min_height_gain": 0.035,
            "target_height_gain": 0.16,
            "vel_threshold": 0.15,
            "memory_decay": 0.99,
        },
    )
    # 上坡后脚跟随奖励：前脚已经踩到高处时，鼓励另一只低处脚离地、抬高并向前跟上。
    uphill_trailing_foot_swing = RewTerm(
        func=mdp.uphill_trailing_foot_swing,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "camera_sensor_cfg": SceneEntityCfg("camera"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "min_forward": 0.08,
            "target_forward": 0.30,
            "min_height_gain": 0.035,
            "target_height_gain": 0.16,
            "min_follow_forward": -0.08,
            "target_follow_forward": 0.12,
            "min_clearance": 0.04,
            "target_clearance": 0.12,
            "terrain_margin": 0.02,
            "vel_threshold": 0.15,
            "memory_decay": 0.99,
        },
    )
    # 高低脚卡住惩罚：一只脚已在前方高处接触时，不希望另一只脚一直留在低处接触。
    uphill_stalled_foothold_penalty = RewTerm(
        func=mdp.uphill_stalled_foothold_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "camera_sensor_cfg": SceneEntityCfg("camera"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "min_forward": 0.08,
            "target_forward": 0.30,
            "min_height_gain": 0.035,
            "target_height_gain": 0.16,
            "min_forward_gap": 0.10,
            "target_forward_gap": 0.35,
            "vel_threshold": 0.15,
            "memory_decay": 0.99,
        },
    )
    # 上坡时摆动脚后撤惩罚：前方有高地形时，不希望摆动脚还往身体后方缩。
    uphill_backward_swing_penalty = RewTerm(
        func=mdp.uphill_backward_swing_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "camera_sensor_cfg": SceneEntityCfg("camera"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            # 允许摆动脚略微在身体后方，超过该距离才惩罚。
            "allowed_backward": 0.08,
            "vel_threshold": 0.15,
            "memory_decay": 0.99,
        },
    )
    # 双脚过近惩罚：横向距离小于 threshold 时给负奖励，防止窄步和绊脚。
    feet_close_xy = RewTerm(
        func=mdp.feet_close_xy_gauss,
        weight=0.4,
        params={
            "threshold": 0.12,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            # std 使用 sqrt(0.05)，控制脚距惩罚曲线的宽度。
            "std": math.sqrt(0.05),
        },
    )
    # 目标步宽奖励：鼓励左右脚横向距离接近 target_width。
    # 基础配置中关闭，YmbotE 等派生配置可以打开。
    feet_lateral_distance = RewTerm(
        func=mdp.feet_lateral_distance_gauss,
        weight=0.0,
        params={
            "target_width": 0.30,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "std": 0.08,
        },
    )
    # 交叉步惩罚：左脚越过身体中线到右侧、右脚越到左侧时惩罚。
    feet_crossing = RewTerm(
        func=mdp.feet_crossing_penalty,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            # 每只脚至少应离身体中线这么远。
            "min_side_distance": 0.04,
        },
    )
    # base 相对脚高度惩罚：用 base 高度减脚平均高度，而不是减世界地面高度，适合台阶/坡面。
    base_height_relative = RewTerm(
        func=mdp.base_height_relative_l2,
        weight=0.0,
        params={
            "target_height": 0.58,
            "asset_cfg": SceneEntityCfg("robot"),
            "foot_asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    # 静止命令下缺少双脚接触的惩罚：站立时希望两只脚都稳稳接地。
    feet_contact_without_command = RewTerm(
        func=mdp.feet_contact_without_command,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "vel_threshold": 0.15,
        },
    )
    # 能耗惩罚：惩罚电机功率平方，normalize_by_stiffness=True 会按关节刚度归一，避免硬关节主导。
    energy = RewTerm(
        func=mdp.motors_power_square,
        weight=-5e-5,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"]),
            "normalize_by_stiffness": True,
        },
    )
    # 冻结上半身：惩罚肩、肘、腕、腰等非腿部关节偏离默认姿态。
    # 对只关注腿部 parkour 的任务，可减少上身乱动带来的捷径。
    freeze_upper_body = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.004,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_wrist.*", "waist_.*"]
            ),
        },
    )

    # =========================
    # Safety rewards：关节/力矩/接触安全约束
    # =========================

    # 关节位置接近/超过软限位时惩罚，避免策略用极限姿态完成任务。
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    # 关节速度接近限制时惩罚；soft_ratio=0.9 表示达到速度上限 90% 后就开始惩罚。
    dof_vel_limits = RewTerm(
        func=mdp.joint_vel_limits,
        weight=-1.0,
        params={"soft_ratio": 0.9, "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    # 实际输出力矩超过限制比例时惩罚，提前约束电机饱和。
    torque_limits = RewTerm(
        func=mdp.applied_torque_limits_by_ratio,
        weight=-0.01,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            # 超过 80% torque limit 即开始惩罚。
            "limit_ratio": 0.8,
        },
    )
    # 非脚部 link 发生不期望接触时惩罚，例如躯干/膝盖撞地或撞障碍。
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            # 正则表达式排除 ankle_roll_link，也就是脚接触允许，其他 link 接触不希望发生。
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*_ankle_roll_link).*"),
            "threshold": 1.0,
        },
    )


@configclass
class RewardsCfg(MultiRewardCfg):
    """奖励组配置，封装 parkour 训练中启用的奖励项集合。"""
    rewards: ParkourRewards = ParkourRewards()


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    # 中文说明：终止条件配置，定义 episode 何时因为跌倒、越界或状态异常结束。

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    terrain_out_bound = DoneTerm(func=mdp.terrain_out_of_bounds, time_out=True, params={"distance_buffer": 2.0})
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"),
            "threshold": 1.0,
        },
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
    root_height = DoneTerm(func=mdp.root_height_below_env_origin_minimum, params={"minimum_height": 0.5})
    unstable_state = DoneTerm(func=mdp.unstable_robot_state)


@configclass
class EventCfg:
    """Configuration for events."""
    # 中文说明：事件配置，定义 startup/reset 等阶段的随机化和状态重置逻辑。

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.6),
            "restitution_range": (0.05, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    # reset
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.2, 0.2),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.2, 0.2),
            },
        },
    )

    register_virtual_obstacles = EventTerm(
        func=instinct_mdp.register_virtual_obstacle_to_sensor,
        mode="startup",
        params={
            "sensor_cfgs": SceneEntityCfg("leg_volume_points"),
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.15, 0.15),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""
    # 中文说明：课程学习配置，定义训练过程中难度如何随表现变化。

    terrain_levels = CurrTerm(
        func=mdp.tracking_exp_vel, params={"lin_vel_threshold": (0.3, 0.6), "ang_vel_threshold": (0.0, 0.0)}
    )


@configclass
class MonitorCfg:
    """MonitorCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    pass


##
# Environment configuration
##


@configclass
class ParkourEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    """Parkour 环境总配置，汇总 scene、observation、reward、event 等所有子配置。"""
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    monitors: MonitorCfg = MonitorCfg()

    def __post_init__(self):
        """Post initialization."""
        # 中文说明：配置对象构造后的二次初始化入口，通常在这里覆盖父类默认场景、事件、奖励或训练参数。
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.sim.physx.gpu_collision_stack_size = 2**29
        # update sensor update periods
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt
