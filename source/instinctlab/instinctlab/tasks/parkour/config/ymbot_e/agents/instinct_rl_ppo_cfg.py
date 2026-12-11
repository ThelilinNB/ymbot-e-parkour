"""Parkour 任务配置与 MDP 组件模块，组织越障任务的环境、奖励、终止和训练配置。

本文件已添加中文导读注释，方便从模块职责开始快速理解代码。
"""

from isaaclab.utils import configclass

from instinctlab.assets.ymbot_e import (
    YMBOT_E_ANKLE_PITCH_ACTION_MAX,
    YMBOT_E_ANKLE_PITCH_ACTION_MIN,
    YMBOT_E_ANKLE_ROLL_ACTION_MAX,
    YMBOT_E_ANKLE_ROLL_ACTION_MIN,
    YMBOT_E_KNEE_ACTION_MAX,
    YMBOT_E_KNEE_ACTION_MIN,
)
from instinctlab.utils.wrappers.instinct_rl import (
    InstinctRlConv2dHeadCfg,
    InstinctRlEncoderMoEActorCriticCfg,
    InstinctRlOnPolicyRunnerCfg,
    InstinctRlPpoAlgorithmCfg,
)


@configclass
class DepthEncoderConv2dCfg(InstinctRlConv2dHeadCfg):
    """DepthEncoderConv2dCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    output_size = 128
    channels = [4]
    kernel_sizes = [3]
    strides = [1]
    hidden_sizes = [256, 256]
    paddings = [1]
    nonlinearity = "ReLU"
    use_maxpool = True
    component_names = [
        "depth_image",
    ]


@configclass
class EncoderConfigs:
    """EncoderConfigs 类，封装 parkour 任务中的一组相关状态和操作。"""
    depth_encoder = DepthEncoderConv2dCfg()


@configclass
class MoEPolicyCfg(InstinctRlEncoderMoEActorCriticCfg):
    """MoEPolicyCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    class_name = (
        "instinctlab.tasks.parkour.config.ymbot_e.agents.safe_knee_moe:"
        "YmbotESafeKneeEncoderMoEActorCritic"
    )
    init_noise_std = 1.0
    num_moe_experts = 4
    actor_hidden_dims = [256, 128, 64]
    critic_hidden_dims = [256, 128, 64]
    activation = "elu"
    encoder_configs = EncoderConfigs()
    critic_encoder_configs = EncoderConfigs()
    # Action order is the 12-joint order in assets/ymbot_e.py.  These bounds are
    # embedded in exported deployment graphs; PPO itself uses raw actions and
    # the environment reward/target clamp defined in the task configuration.
    action_output_clip_min: list[float] = [
        -float("inf"),
        -float("inf"),
        -float("inf"),
        YMBOT_E_KNEE_ACTION_MIN,
        YMBOT_E_ANKLE_PITCH_ACTION_MIN,
        YMBOT_E_ANKLE_ROLL_ACTION_MIN,
        -float("inf"),
        -float("inf"),
        -float("inf"),
        YMBOT_E_KNEE_ACTION_MIN,
        YMBOT_E_ANKLE_PITCH_ACTION_MIN,
        YMBOT_E_ANKLE_ROLL_ACTION_MIN,
    ]
    action_output_clip_max: list[float] = [
        float("inf"),
        float("inf"),
        float("inf"),
        YMBOT_E_KNEE_ACTION_MAX,
        YMBOT_E_ANKLE_PITCH_ACTION_MAX,
        YMBOT_E_ANKLE_ROLL_ACTION_MAX,
        float("inf"),
        float("inf"),
        float("inf"),
        YMBOT_E_KNEE_ACTION_MAX,
        YMBOT_E_ANKLE_PITCH_ACTION_MAX,
        YMBOT_E_ANKLE_ROLL_ACTION_MAX,
    ]
    # Optional per-joint cap for the Gaussian exploration standard deviation.
    # Keep this disabled for the original PPO task.  The AMP safe-resume
    # configuration enables it because a resumed policy can otherwise retain
    # large Adam momentum on ``std`` and repeatedly hit the new ankle limits.
    action_std_clip_max: list[float] | None = None


@configclass
class AlgorithmCfg(InstinctRlPpoAlgorithmCfg):
    """AlgorithmCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    class_name = "PPO"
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


@configclass
class YmbotEParkourPPORunnerCfg(InstinctRlOnPolicyRunnerCfg):
    """YmbotEParkourPPORunnerCfg 配置类，集中保存 parkour 任务中该模块需要的超参数和开关。"""
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 5000
    experiment_name = "ymbot_e_parkour"
    resume = False
    load_run = ""
    empirical_normalization = False
    policy = MoEPolicyCfg()
    algorithm = AlgorithmCfg()
