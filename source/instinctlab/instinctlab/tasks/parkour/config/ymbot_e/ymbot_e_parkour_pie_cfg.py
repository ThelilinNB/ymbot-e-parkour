"""Parkour 任务配置与 MDP 组件模块，组织越障任务的环境、奖励、终止和训练配置。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

import instinctlab.tasks.parkour.mdp as mdp
from instinctlab.tasks.parkour.config.parkour_env_cfg import ObservationsCfg, SceneCfg

from .ymbot_e_parkour_target_ppo_cfg import YmbotEParkourEnvCfg, YmbotEParkourEnvCfg_PLAY


@configclass
class YmbotEPieSceneCfg(SceneCfg):
    """YmbotEPieSceneCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    terrain_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )


@configclass
class YmbotEPiePolicyObservationsCfg(ObservationsCfg.PolicyCfg):
    """YmbotEPiePolicyObservationsCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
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


@configclass
class YmbotEPieCriticObservationsCfg(ObservationsCfg.CriticCfg):
    """YmbotEPieCriticObservationsCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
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
    terrain_height_scan = ObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("terrain_height_scanner")},
        clip=(-20.0, 20.0),
    )


@configclass
class YmbotEPieObservationsCfg(ObservationsCfg):
    """YmbotEPieObservationsCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    policy: YmbotEPiePolicyObservationsCfg = YmbotEPiePolicyObservationsCfg()
    critic: YmbotEPieCriticObservationsCfg = YmbotEPieCriticObservationsCfg()


@configclass
class YmbotEParkourPieEnvCfg(YmbotEParkourEnvCfg):
    """YmbotEParkourPieEnvCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    scene: YmbotEPieSceneCfg = YmbotEPieSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: YmbotEPieObservationsCfg = YmbotEPieObservationsCfg()


@configclass
class YmbotEParkourPieEnvCfg_PLAY(YmbotEParkourEnvCfg_PLAY):
    """YmbotEParkourPieEnvCfg_PLAY 类，封装 parkour 任务中的一组相关状态和操作。"""
    scene: YmbotEPieSceneCfg = YmbotEPieSceneCfg(num_envs=10, env_spacing=2.5)
    observations: YmbotEPieObservationsCfg = YmbotEPieObservationsCfg()
