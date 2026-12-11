"""Parkour 任务配置与 MDP 组件模块，组织越障任务的环境、奖励、终止和训练配置。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from isaaclab.utils import configclass

from instinctlab.tasks.parkour.config.ymbot_e.agents.pie import PiePPO  # noqa: F401
from instinctlab.utils.wrappers.instinct_rl import (
    InstinctRlActorCriticCfg,
    InstinctRlOnPolicyRunnerCfg,
    InstinctRlPpoAlgorithmCfg,
)


@configclass
class YmbotEPiePolicyCfg(InstinctRlActorCriticCfg):
    """YmbotEPiePolicyCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    class_name = "instinctlab.tasks.parkour.config.ymbot_e.agents.pie:PieActorCritic"
    init_noise_std = 1.0
    actor_hidden_dims = [512, 256, 128]
    critic_hidden_dims = [512, 256, 128]
    activation = "elu"

    depth_component = "depth_image"
    current_components = [
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "joint_pos",
        "joint_vel",
        "actions",
    ]
    current_component_dims = {
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "velocity_commands": 3,
        "joint_pos": 12,
        "joint_vel": 12,
        "actions": 12,
    }
    history_components = current_components
    history_encoder_dims = [256, 128]
    history_latent_dim = 64

    depth_encoder_channels = [32, 64]
    depth_token_dim = 64
    cross_attention_dim = 64
    cross_attention_heads = 8
    depth_latent_dim = 128
    cross_attention_dropout = 0.0

    use_velocity_estimation = True
    velocity_dim = 3
    use_terrain_reconstruction = True
    terrain_scan_dim = 187
    terrain_decoder_dims = [256, 128]
    terrain_front_only = True
    terrain_grid_cols = 17
    terrain_grid_rows = 11
    terrain_x_min = 0.0
    terrain_resolution = 0.1


@configclass
class YmbotEPieAlgorithmCfg(InstinctRlPpoAlgorithmCfg):
    """YmbotEPieAlgorithmCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    class_name = "PiePPO"
    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.006
    num_learning_epochs = 5
    num_mini_batches = 4
    learning_rate = 1.0e-3
    schedule = "adaptive"
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.01
    max_grad_norm = 1.0

    velocity_loss_coef = 1.0
    velocity_loss_warmup_iters = 0
    velocity_target_component = "base_lin_vel"
    velocity_dim = 3
    terrain_reconstruction_loss_coef = 0.5
    terrain_reconstruction_warmup_iters = 500
    terrain_target_component = "terrain_height_scan"
    terrain_target_clip = 1.0


@configclass
class YmbotEParkourPiePPORunnerCfg(InstinctRlOnPolicyRunnerCfg):
    """YmbotEParkourPiePPORunnerCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 5000
    experiment_name = "ymbot_e_parkour_pie"
    resume = False
    load_run = ""
    empirical_normalization = False
    policy = YmbotEPiePolicyCfg()
    algorithm = YmbotEPieAlgorithmCfg()
