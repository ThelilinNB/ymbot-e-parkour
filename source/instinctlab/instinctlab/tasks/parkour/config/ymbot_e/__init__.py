import gymnasium as gym

from . import agents

task_entry = "instinctlab.tasks.parkour.config.ymbot_e"


gym.register(
    id="Instinct-Parkour-Target-YmbotE-12Dof-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.ymbot_e_parkour_target_ppo_cfg:YmbotEParkourEnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_ppo_cfg:YmbotEParkourPPORunnerCfg",
        "flash_sac_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_flash_sac_cfg:YmbotEParkourFlashSACRunnerCfg"
        ),
    },
)


gym.register(
    id="Instinct-Parkour-Target-YmbotE-12Dof-Play-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.ymbot_e_parkour_target_ppo_cfg:YmbotEParkourEnvCfg_PLAY",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_ppo_cfg:YmbotEParkourPPORunnerCfg",
        "flash_sac_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_flash_sac_cfg:YmbotEParkourFlashSACRunnerCfg"
        ),
    },
)


gym.register(
    id="Instinct-Parkour-Target-Amp-YmbotE-12Dof-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.ymbot_e_parkour_target_amp_cfg:YmbotEParkourAmpEnvCfg",
        "instinct_rl_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_amp_cfg:YmbotEParkourAmpRunnerCfg"
        ),
        "flash_sac_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_flash_sac_cfg:"
            "YmbotEParkourAmpFlashSACRunnerCfg"
        ),
    },
)


gym.register(
    id="Instinct-Parkour-Target-Amp-YmbotE-12Dof-Play-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{task_entry}.ymbot_e_parkour_target_amp_cfg:YmbotEParkourAmpEnvCfg_PLAY"
        ),
        "instinct_rl_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_amp_cfg:YmbotEParkourAmpRunnerCfg"
        ),
        "flash_sac_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_flash_sac_cfg:"
            "YmbotEParkourAmpFlashSACRunnerCfg"
        ),
    },
)


gym.register(
    id="Instinct-Parkour-PIE-YmbotE-12Dof-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.ymbot_e_parkour_pie_cfg:YmbotEParkourPieEnvCfg",
        "instinct_rl_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_pie_cfg:YmbotEParkourPiePPORunnerCfg"
        ),
    },
)


gym.register(
    id="Instinct-Parkour-PIE-YmbotE-12Dof-Play-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.ymbot_e_parkour_pie_cfg:YmbotEParkourPieEnvCfg_PLAY",
        "instinct_rl_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_pie_cfg:YmbotEParkourPiePPORunnerCfg"
        ),
    },
)
