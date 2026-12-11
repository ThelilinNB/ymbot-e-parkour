"""AMP/WASABI runner for the independent 12-DoF YmbotE parkour task."""

from isaaclab.utils import configclass

from .instinct_rl_ppo_cfg import AlgorithmCfg, MoEPolicyCfg, YmbotEParkourPPORunnerCfg


@configclass
class YmbotEAmpSafeResumePolicyCfg(MoEPolicyCfg):
    """Exploration envelope for fine-tuning an existing parkour policy.

    The values follow the 12-action order (left leg, then right leg) and sit
    slightly above the corresponding standard deviations in the stable
    pre-ankle-limit ``model_75000.pt``.  They therefore retain useful
    exploration without allowing the resumed optimizer to inflate ankle noise
    back to the level that caused frequent joint-limit terminations.
    """

    action_std_clip_max: list[float] = [
        0.12,  # left hip pitch
        0.30,  # left hip roll
        0.08,  # left hip yaw
        0.24,  # left knee
        0.45,  # left ankle pitch
        0.27,  # left ankle roll
        0.12,  # right hip pitch
        0.30,  # right hip roll
        0.08,  # right hip yaw
        0.24,  # right knee
        0.45,  # right ankle pitch
        0.27,  # right ankle roll
    ]


@configclass
class YmbotEAmpAlgorithmCfg(AlgorithmCfg):
    """Discriminator configuration."""

    class_name = "WasabiPPO"
    # Fine-tuning under narrower physical ankle limits should refine the
    # existing gait, not recreate the high-noise exploration phase.
    entropy_coef = 0.003
    clip_min_std = 0.05
    discriminator_kwargs = {
        "hidden_sizes": [1024, 512],
        "nonlinearity": "ReLU",
    }
    # The former 0.10 scale was too weak to dislodge a resumed
    # double-support stair gait from its local optimum.
    discriminator_reward_coef = 0.25
    discriminator_reward_type = "quad"
    discriminator_loss_func = "MSELoss"
    discriminator_gradient_penalty_coef = 5.0
    discriminator_optimizer_class_name = "AdamW"
    discriminator_weight_decay_coef = 3.0e-4
    discriminator_logit_weight_decay_coef = 0.04
    discriminator_optimizer_kwargs = {
        "lr": 1.0e-4,
        "betas": [0.9, 0.999],
    }


@configclass
class YmbotEParkourAmpRunnerCfg(YmbotEParkourPPORunnerCfg):
    """Keep the old actor/critic architecture while adding a discriminator."""

    experiment_name = "ymbot_e_parkour_amp"
    # Fine-tuning checkpoints are inexpensive enough to keep every 1000
    # iterations.  This avoids losing nearly 5000 iterations when inspecting
    # or stopping a plateaued run.
    save_interval = 1000
    policy = YmbotEAmpSafeResumePolicyCfg()
    algorithm = YmbotEAmpAlgorithmCfg()
