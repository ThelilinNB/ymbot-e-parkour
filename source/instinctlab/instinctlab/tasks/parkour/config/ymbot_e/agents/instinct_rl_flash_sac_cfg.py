"""FlashSAC + AMP configuration for the 12-DoF YmbotE parkour task."""

from __future__ import annotations

from isaaclab.utils import configclass

from instinctlab.assets.ymbot_e import (
    YMBOT_E_ANKLE_PITCH_ACTION_MAX,
    YMBOT_E_ANKLE_PITCH_ACTION_MIN,
    YMBOT_E_ANKLE_ROLL_ACTION_MAX,
    YMBOT_E_ANKLE_ROLL_ACTION_MIN,
    YMBOT_E_KNEE_ACTION_MAX,
    YMBOT_E_KNEE_ACTION_MIN,
)

from .instinct_rl_ppo_cfg import EncoderConfigs


@configclass
class YmbotEFlashSACNetworkCfg:
    # Reuse the successful PPO task's spatial depth encoder. Feeding all
    # 4,968 flattened values directly to the low-dimensional UniLab embedder
    # discards the image structure and converges to a command-ignoring policy.
    actor_encoder_configs: EncoderConfigs = EncoderConfigs()
    critic_encoder_configs: EncoderConfigs = EncoderConfigs()
    actor_hidden_dim: int = 256
    critic_hidden_dim: int = 512
    actor_num_blocks: int = 2
    critic_num_blocks: int = 2
    num_atoms: int = 101
    critic_min_v: float = -5.0
    critic_max_v: float = 5.0
    actor_bc_alpha: float = 0.0
    actor_noise_zeta_mu: float = 2.0
    # Re-sample exploration every control step.  Holding the same random
    # action for up to 16 steps repeatedly drove the low-range ankle joints
    # into their termination limits, even with conservative position targets.
    actor_noise_zeta_max: int = 1
    # Training keeps the unsaturated tanh action so SAC receives a valid
    # continuous-action gradient. Deterministic play and exported ONNX graphs
    # apply these per-joint bounds as a final deployment safety layer.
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


@configclass
class YmbotEFlashSACAlgorithmCfg:
    # Match the longer horizon used by the working parkour PPO policy.
    gamma: float = 0.99
    tau: float = 0.01
    actor_lr: float = 3.0e-4
    critic_lr: float = 3.0e-4
    temp_initial_value: float = 0.01
    # Retain more exploration than the low-dimensional control default.  The
    # 0.15 target collapsed the temperature before task reward improved.  The
    # policy first learns locomotion at 0.30, then reduces per-step jitter once
    # the terrain curriculum is active.
    temp_target_sigma: float = 0.30
    temp_target_sigma_end: float = 0.20
    temp_target_sigma_anneal_start: int = 10_000
    temp_target_sigma_anneal_end: int = 30_000
    temp_target_entropy: float | None = None
    learning_rate_init: float = 3.0e-4
    learning_rate_peak: float = 3.0e-4
    learning_rate_end: float = 1.5e-4
    learning_rate_warmup_steps: int = 0
    learning_rate_decay_steps: int = 800000
    normalize_reward: bool = True
    normalized_g_max: float = 5.0
    obs_normalization: bool = False
    use_amp: bool = True
    amp_dtype: str = "auto"
    # torch.compile is available as an opt-in Hydra override.  Keeping it off
    # by default avoids a long first-iteration compile during initial trials.
    use_compile: bool = False


@configclass
class YmbotEFlashSACAmpCfg:
    enabled: bool = True
    hidden_sizes: list[int] = [1024, 512]
    nonlinearity: str = "ReLU"
    # At 0.20 WASABI contributed about +0.09/step while the task contribution
    # was commonly only +0.02/step, so style/survival dominated stair progress.
    reward_coef: float = 0.05
    reward_type: str = "quad"
    loss_func: str = "MSELoss"
    gradient_penalty_coef: float = 5.0
    weight_decay_coef: float = 3.0e-4
    logit_weight_decay_coef: float = 0.04
    learning_rate: float = 1.0e-4
    betas: list[float] = [0.9, 0.999]
    optimizer_weight_decay: float = 0.01


@configclass
class YmbotEParkourAmpFlashSACRunnerCfg:
    """Task-sized FlashSAC defaults; selected only with ``--algorithm flashsac``."""

    seed: int = 42
    device: str = "cuda:0"
    # Parkour produces a roughly 5k-dimensional visual observation.  The
    # following defaults retain 262,144 fp16 transitions while spreading them
    # over 256 simulator steps, instead of collecting thousands of new
    # transitions much faster than the learner can consume them.
    num_envs: int = 1024
    replay_buffer_steps: int = 256
    replay_device: str = "cuda"
    replay_dtype: str = "float16"
    batch_size: int = 512
    # Start after 65,536 transitions and train the critic on four replay
    # samples per newly collected transition:
    #     8 updates * batch 512 / 1024 environments = UTD 4.
    learning_starts: int = 64
    updates_per_step: int = 8
    policy_frequency: int = 2
    max_iterations: int = 100000
    save_interval: int = 5000
    log_interval: int = 10
    # Raw policy/critic terms plus post-depth-encoder BatchNorm ranges.  This
    # makes observation scale drift and non-finite values directly visible in
    # TensorBoard without paying the reduction cost every logging iteration.
    observation_log_interval: int = 100
    # Rich terminal dashboard refreshes independently from TensorBoard's
    # log_interval. It automatically falls back to one-line logs when stdout
    # is redirected or is not an interactive terminal.
    rich_logging: bool = True
    log_refresh_rate: float = 4.0
    # Keep live redraws out of terminal scrollback. A compact final line is
    # printed after the alternate screen closes.
    log_alternate_screen: bool = True
    experiment_name: str = "ymbot_e_parkour_amp_flash_sac"
    run_name: str = ""
    resume: bool = False
    load_run: str | None = ".*"
    load_checkpoint: str = "model_.*.pt"
    init_at_random_ep_len: bool = False
    network: YmbotEFlashSACNetworkCfg = YmbotEFlashSACNetworkCfg()
    algorithm: YmbotEFlashSACAlgorithmCfg = YmbotEFlashSACAlgorithmCfg()
    amp: YmbotEFlashSACAmpCfg = YmbotEFlashSACAmpCfg()


@configclass
class YmbotEParkourFlashSACRunnerCfg(YmbotEParkourAmpFlashSACRunnerCfg):
    """FlashSAC configuration for the original non-AMP YmbotE parkour task."""

    experiment_name: str = "ymbot_e_parkour_flash_sac"
    # The base environment has no amp_policy / amp_reference observation
    # groups. Keep the same SAC and replay settings, but omit WASABI entirely.
    amp: YmbotEFlashSACAmpCfg = YmbotEFlashSACAmpCfg(enabled=False)
