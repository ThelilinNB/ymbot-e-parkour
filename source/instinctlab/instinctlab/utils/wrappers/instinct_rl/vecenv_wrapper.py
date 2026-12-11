from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from typing import TYPE_CHECKING, Dict

from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg

from instinct_rl.env import VecEnv


class InstinctRlVecEnvWrapper(VecEnv):
    """Wraps around Isaac Lab environment for Instinct-RL library
    Reference:
       https://github.com/project-instinct/instinct_rl/blob/master/instinct_rl/env/vec_env.py
    """

    def __init__(self, env: ManagerBasedRLEnv):
        """Initializes the wrapper.

        Note:
            The wrapper calls :meth:`reset` at the start since the RSL-RL runner does not call reset.

        Args:
            env: The environment to wrap around.

        Raises:
            ValueError: When the environment is not an instance of :class:`ManagerBasedRLEnv` or :class:`DirectRLEnv`.
        """
        # check that input is valid
        if not isinstance(env.unwrapped, ManagerBasedRLEnv) and not isinstance(env.unwrapped, DirectRLEnv):
            raise ValueError(
                "The environment must be inherited from ManagerBasedRLEnv or DirectRLEnv. Environment type:"
                f" {type(env)}"
            )
        # initialize the wrapper
        self.env = env
        # store information required by wrapper
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length
        if hasattr(self.unwrapped, "action_manager"):
            self.num_actions = self.unwrapped.action_manager.total_action_dim
        else:
            self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)
        if hasattr(self.unwrapped, "observation_manager"):
            num_obs_dims = self.unwrapped.observation_manager.group_obs_term_dim["policy"]
            num_obs_dims = [torch.prod(torch.tensor(dim, device="cpu")).item() for dim in num_obs_dims]
            self.num_obs = int(sum(num_obs_dims))
        else:
            # Not checked for DiectRlEnv
            self.num_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["policy"])
        # -- privileged observations
        if (
            hasattr(self.unwrapped, "observation_manager")
            and "critic" in self.unwrapped.observation_manager.group_obs_dim
        ):
            num_obs_dims = self.unwrapped.observation_manager.group_obs_term_dim["critic"]
            num_obs_dims = [torch.prod(torch.tensor(dim, device="cpu")).item() for dim in num_obs_dims]
            self.num_critic_obs = int(sum(num_obs_dims))
        elif hasattr(self.unwrapped, "num_states") and "critic" in self.unwrapped.single_observation_space:
            # Not checked for DiectRlEnv
            self.num_critic_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["critic"])
        else:
            self.num_critic_obs = None
        # reset at the start since the Instinct-RL runner does not call reset
        self.env.reset()

    def __str__(self):
        """Returns the wrapper name and the :attr:`env` representation string."""
        return f"<{type(self).__name__}{self.env}>"

    def __repr__(self):
        """Returns the string representation of the wrapper."""
        return str(self)

    """
    Properties -- Gym.Wrapper
    """

    @property
    def cfg(self) -> ManagerBasedRLEnvCfg:
        """Returns the configuration class instance of the environment."""
        return self.unwrapped.cfg

    @property
    def render_mode(self) -> str | None:
        """Returns the :attr:`Env` :attr:`render_mode`."""
        return self.env.render_mode

    @property
    def observation_space(self) -> gym.Space:
        """Returns the :attr:`Env` :attr:`observation_space`."""
        return self.env.observation_space

    @property
    def action_space(self) -> gym.Space:
        """Returns the :attr:`Env` :attr:`action_space`."""
        return self.env.action_space

    @classmethod
    def class_name(cls) -> str:
        """Returns the class name of the wrapper."""
        return cls.__name__

    @property
    def unwrapped(self) -> ManagerBasedRLEnv | DirectRLEnv:
        """Returns the base environment of the wrapper.

        This will be the bare :class:`gymnasium.Env` environment, underneath all layers of wrappers.
        """
        return self.env.unwrapped

    """
    Properties
    """

    def get_observations(self) -> tuple[torch.Tensor, dict]:
        """Returns the current observations of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            obs_pack = self.unwrapped.observation_manager.compute()
        else:
            obs_pack = self.unwrapped._get_observations()
        obs_pack = self._flatten_all_obs_groups(obs_pack)
        return obs_pack["policy"], {"observations": obs_pack}

    def get_reward_term_means(self) -> tuple[list[str], torch.Tensor]:
        """Return device-side mean contributions for the current reward terms.

        FlashSAC uses this optional interface only when refreshing its logger,
        so normal environment steps do not introduce reward logging kernels or
        GPU-to-CPU synchronization.
        """
        reward_manager = getattr(self.unwrapped, "reward_manager", None)
        getter = getattr(reward_manager, "get_termwise_reward_means", None)
        if getter is None:
            return [], torch.empty(0, dtype=torch.float, device=self.device)
        return getter(dt_scaled=True)

    @torch.no_grad()
    def get_terrain_diagnostics(self) -> dict[str, torch.Tensor]:
        """Return terrain levels grouped by semantic sub-terrain name."""
        scene = getattr(self.unwrapped, "scene", None)
        terrain = getattr(scene, "terrain", None)
        levels = getattr(terrain, "terrain_levels", None)
        terrain_types = getattr(terrain, "terrain_types", None)
        generator_cfg = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
        if levels is None or terrain_types is None or generator_cfg is None:
            return {}

        sub_terrains = generator_cfg.sub_terrains
        proportions = np.asarray(
            [sub_cfg.proportion for sub_cfg in sub_terrains.values()], dtype=np.float64
        )
        total = float(proportions.sum())
        if total <= 0.0:
            return {}
        cumulative = np.cumsum(proportions / total)
        column_sub_indices = np.asarray(
            [
                np.min(
                    np.where(
                        column / generator_cfg.num_cols + 0.001 < cumulative
                    )[0]
                )
                for column in range(generator_cfg.num_cols)
            ],
            dtype=np.int64,
        )

        diagnostics: dict[str, torch.Tensor] = {}
        for sub_index, name in enumerate(sub_terrains):
            columns = np.flatnonzero(column_sub_indices == sub_index)
            if columns.size == 0:
                continue
            column_ids = torch.as_tensor(columns, device=terrain_types.device)
            mask = torch.isin(terrain_types, column_ids)
            if not bool(mask.any()):
                continue
            sub_levels = levels[mask].float()
            diagnostics[f"{name}/mean_level"] = sub_levels.mean()
            diagnostics[f"{name}/min_level"] = sub_levels.min()
            diagnostics[f"{name}/max_level"] = sub_levels.max()
        return diagnostics

    @torch.no_grad()
    def get_joint_safety_diagnostics(self) -> dict[str, torch.Tensor]:
        """Return reduced raw-action, target, and limit-margin metrics.

        The method is intentionally optional and returns an empty dictionary
        for tasks without the YmbotE protected joints.  FlashSAC calls it only
        at its low-frequency observation logging interval.
        """
        action_manager = getattr(self.unwrapped, "action_manager", None)
        scene = getattr(self.unwrapped, "scene", None)
        termination_cfgs = getattr(self.cfg, "terminations", None)
        if action_manager is None or scene is None or termination_cfgs is None:
            return {}
        try:
            action_term = action_manager.get_term("joint_pos")
        except KeyError:
            return {}

        joint_names = getattr(action_term, "_joint_names", None)
        joint_ids = getattr(action_term, "_joint_ids", None)
        asset = getattr(action_term, "_asset", None)
        if not joint_names or joint_ids is None or asset is None:
            return {}

        actual = asset.data.joint_pos[:, joint_ids]
        raw_actions = action_term.raw_actions
        targets = action_term.processed_actions
        if actual.shape != raw_actions.shape or targets.shape != raw_actions.shape:
            return {}

        reward_groups = getattr(self.cfg, "rewards", None)
        reward_terms = getattr(reward_groups, "rewards", reward_groups)
        diagnostics: dict[str, torch.Tensor] = {}
        for joint_type in ("knee", "ankle_pitch", "ankle_roll"):
            termination_cfg = getattr(
                termination_cfgs, f"{joint_type}_position_limit", None
            )
            if termination_cfg is None:
                continue
            bounds = termination_cfg.params.get("bounds")
            if bounds is None:
                continue
            lower, upper = float(bounds[0]), float(bounds[1])

            reward_cfg = getattr(reward_terms, f"{joint_type}_pos_limits", None)
            activation_margin = (
                float(reward_cfg.params.get("activation_margin", 0.0))
                if reward_cfg is not None
                else 0.0
            )
            if activation_margin <= 0.0:
                activation_margin = 0.1 * (upper - lower)

            for index, joint_name in enumerate(joint_names):
                if f"_{joint_type}_joint" not in joint_name:
                    continue
                if "left_" in joint_name:
                    side = "left"
                elif "right_" in joint_name:
                    side = "right"
                else:
                    side = "unknown"
                prefix = f"{side}_{joint_type}"
                joint_actual = actual[:, index]
                joint_target = targets[:, index]
                joint_raw = raw_actions[:, index]
                lower_margin = joint_actual - lower
                upper_margin = upper - joint_actual
                closest_margin = torch.minimum(lower_margin, upper_margin)

                diagnostics[f"{prefix}/actual_mean_rad"] = joint_actual.mean()
                diagnostics[f"{prefix}/actual_min_rad"] = joint_actual.min()
                diagnostics[f"{prefix}/actual_max_rad"] = joint_actual.max()
                diagnostics[f"{prefix}/target_mean_rad"] = joint_target.mean()
                diagnostics[f"{prefix}/target_min_rad"] = joint_target.min()
                diagnostics[f"{prefix}/target_max_rad"] = joint_target.max()
                diagnostics[f"{prefix}/raw_action_mean"] = joint_raw.mean()
                diagnostics[f"{prefix}/raw_action_std"] = joint_raw.std(unbiased=False)
                diagnostics[f"{prefix}/raw_action_min"] = joint_raw.min()
                diagnostics[f"{prefix}/raw_action_max"] = joint_raw.max()
                diagnostics[f"{prefix}/closest_margin_mean_rad"] = closest_margin.mean()
                diagnostics[f"{prefix}/closest_margin_min_rad"] = closest_margin.min()
                diagnostics[f"{prefix}/near_limit_fraction"] = (
                    closest_margin < activation_margin
                ).float().mean()
        return diagnostics

    @property
    def episode_length_buf(self) -> torch.Tensor:
        """The episode length buffer."""
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        """Set the episode length buffer.

        Note:
            This is needed to perform random initialization of episode lengths in RSL-RL.
        """
        self.unwrapped.episode_length_buf = value

    @property
    def num_rewards(self) -> int:
        return self.unwrapped.num_rewards

    """
    Operations - MDP
    """

    def seed(self, seed: int = -1) -> int:  # noqa: D102
        return self.unwrapped.seed(seed)

    def reset(self) -> tuple[torch.Tensor, dict]:  # noqa: D102
        # reset the environment
        obs_pack, _ = self.env.reset()
        obs_pack = self._flatten_all_obs_groups(obs_pack)
        # return observations
        return obs_pack["policy"], {"observations": obs_pack}

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # record step information
        obs_pack, rew, terminated, truncated, extras = self.env.step(actions)
        obs_pack = self._flatten_all_obs_groups(obs_pack)
        # compute dones for compatibility with RSL-RL
        dones = (terminated | truncated).to(dtype=torch.long)
        # move extra observations to the extras dict

        extras["observations"] = obs_pack
        # move time out information to the extras dict
        # this is only needed for infinite horizon tasks
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated

        # return the step information
        obs = obs_pack["policy"]
        if isinstance(rew, dict):
            # returned by multi-reward manager
            rew = self._stack_rewards(rew)
        else:
            # returned by regular reward manager
            # make sure rewards are always in shape of [batch, num_rewards]
            rew = rew.unsqueeze(1)
        return obs, rew, dones, extras

    def close(self):  # noqa: D102
        return self.env.close()

    """
    Operations -- Instinct-RL
    """

    def get_obs_segments(self, group_name: str = "policy"):
        obs_term_names = self.unwrapped.observation_manager.active_terms[group_name]
        obs_term_dims = self.unwrapped.observation_manager.group_obs_term_dim[group_name]
        return self._get_obs_segments(obs_term_names, obs_term_dims)

    def _get_obs_segments(self, obs_term_names, obs_term_dims):
        # assuming the computed obs_term_dim is in the same order as the obs_cfg
        # From Python 3.6+, dictionaries are ordered by insertion order
        obs_segments = dict()
        for term_name, term_dim in zip(obs_term_names, obs_term_dims):
            obs_segments[term_name] = term_dim

        return obs_segments

    def get_obs_format(self) -> dict[str, dict[str, tuple]]:
        """Returns the observation information for all observation groups.
        Using this interface, so that, the algorithm / policy should not access env directly.
        But let the runner access env to get critical information.
        """
        obs_format = dict()
        for group_name in self.unwrapped.observation_manager.active_terms.keys():
            obs_format[group_name] = self.get_obs_segments(group_name)
        return obs_format

    """
    Internal Helpers
    """

    def _flatten_obs_group(self, obs_group: dict) -> torch.Tensor:
        """Considering observation_manager only concatenate observation terms of 1D tensors,
        this function flattens the observation terms of different shape and concatenate into
        a single tensor.
        """
        obs = []
        for obs_term, obs_value in obs_group.items():
            obs.append(obs_value.flatten(start_dim=1))
        obs = torch.cat(obs, dim=1)
        return obs

    def _flatten_all_obs_groups(self, obs_pack: dict) -> dict:
        obs_pack_ = dict()
        for obs_group_name, obs_group in obs_pack.items():
            obs_pack_[obs_group_name] = self._flatten_obs_group(obs_group) if isinstance(obs_group, dict) else obs_group
        return obs_pack_

    def _stack_rewards(self, rewards_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        rewards = []
        for reward_term, reward_value in rewards_dict.items():
            rewards.append(reward_value)
        rewards = torch.stack(rewards, dim=-1)
        return rewards
