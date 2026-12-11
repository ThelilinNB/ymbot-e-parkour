# SPDX-License-Identifier: Apache-2.0

"""Synchronous FlashSAC runner for InstinctLab's Isaac Lab vector environments."""

from __future__ import annotations

import math
import os
import statistics
import time
from collections import defaultdict, deque
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter

from instinct_rl.env import VecEnv
from instinct_rl.modules import Discriminator

from .learner import FlashSACLearner
from .logger import FlashSACLiveLogger, FlashSACLogSnapshot


def _flat_size(segment: dict[str, tuple[int, ...]]) -> int:
    return int(sum(math.prod(shape) for shape in segment.values()))


class FlashSACReplayBuffer:
    """Compact replay storage for an in-process GPU vector environment.

    Observations are stored in fp16 by default.  That is important for the
    parkour task, whose policy and critic inputs each contain eight processed
    depth frames. Samples are converted back to fp32 before learner updates.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        storage_device: torch.device,
        storage_dtype: torch.dtype,
        amp_state_dim: int = 0,
    ):
        if capacity <= 0:
            raise ValueError("FlashSAC replay capacity must be positive")
        self.capacity = capacity
        self.device = storage_device
        self.dtype = storage_dtype
        self.ptr = 0
        self.size = 0
        self.obs = torch.empty(capacity, obs_dim, device=storage_device, dtype=storage_dtype)
        self.next_obs = torch.empty_like(self.obs)
        self.critic = torch.empty(capacity, critic_obs_dim, device=storage_device, dtype=storage_dtype)
        self.next_critic = torch.empty_like(self.critic)
        self.actions = torch.empty(capacity, action_dim, device=storage_device, dtype=storage_dtype)
        self.rewards = torch.empty(capacity, device=storage_device, dtype=torch.float32)
        self.dones = torch.empty(capacity, device=storage_device, dtype=torch.float32)
        self.truncated = torch.empty(capacity, device=storage_device, dtype=torch.float32)
        self.amp_actor = (
            torch.empty(capacity, amp_state_dim, device=storage_device, dtype=storage_dtype)
            if amp_state_dim > 0
            else None
        )
        self.amp_reference = torch.empty_like(self.amp_actor) if self.amp_actor is not None else None

    @property
    def allocated_bytes(self) -> int:
        tensors = [
            self.obs,
            self.next_obs,
            self.critic,
            self.next_critic,
            self.actions,
            self.rewards,
            self.dones,
            self.truncated,
        ]
        if self.amp_actor is not None:
            tensors.extend([self.amp_actor, self.amp_reference])
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors if tensor is not None)

    def _copy(self, target: torch.Tensor, source: torch.Tensor, start: int) -> None:
        source = source.detach().to(device=self.device, dtype=target.dtype)
        count = source.shape[0]
        first = min(count, self.capacity - start)
        target[start : start + first].copy_(source[:first])
        if first < count:
            target[: count - first].copy_(source[first:])

    def add(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        critic: torch.Tensor,
        next_critic: torch.Tensor,
        amp_actor: torch.Tensor | None = None,
        amp_reference: torch.Tensor | None = None,
    ) -> None:
        count = obs.shape[0]
        if count > self.capacity:
            raise ValueError(f"Replay add batch ({count}) exceeds capacity ({self.capacity})")
        start = self.ptr % self.capacity
        for target, source in (
            (self.obs, obs),
            (self.actions, actions),
            (self.rewards, rewards),
            (self.next_obs, next_obs),
            (self.dones, dones),
            (self.truncated, truncated),
            (self.critic, critic),
            (self.next_critic, next_critic),
        ):
            self._copy(target, source, start)
        if self.amp_actor is not None:
            if amp_actor is None or amp_reference is None:
                raise ValueError("AMP-enabled FlashSAC replay requires policy and reference states")
            self._copy(self.amp_actor, amp_actor, start)
            self._copy(self.amp_reference, amp_reference, start)
        self.ptr += count
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size: int, learner_device: torch.device) -> dict[str, torch.Tensor]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        indices = torch.randint(0, self.size, (batch_size,), device=self.device)

        def sample_tensor(tensor: torch.Tensor) -> torch.Tensor:
            return tensor[indices].to(device=learner_device, dtype=torch.float32, non_blocking=True)

        batch = {
            "obs": sample_tensor(self.obs),
            "next_obs": sample_tensor(self.next_obs),
            "actions": sample_tensor(self.actions),
            "rewards": sample_tensor(self.rewards),
            "dones": sample_tensor(self.dones),
            "truncated": sample_tensor(self.truncated),
            "critic": sample_tensor(self.critic),
            "next_critic": sample_tensor(self.next_critic),
        }
        if self.amp_actor is not None:
            batch["amp_actor"] = sample_tensor(self.amp_actor)
            batch["amp_reference"] = sample_tensor(self.amp_reference)
        return batch


class AmpDiscriminatorTrainer:
    """WASABI discriminator retained when FlashSAC replaces PPO."""

    def __init__(self, input_segment: dict[str, tuple[int, ...]], cfg: dict[str, Any], device: torch.device):
        self.device = device
        self.reward_coef = float(cfg.get("reward_coef", 0.0))
        self.reward_type = str(cfg.get("reward_type", "quad"))
        self.loss_type = str(cfg.get("loss_func", "MSELoss"))
        self.gradient_penalty_coef = float(cfg.get("gradient_penalty_coef", 5.0))
        self.weight_decay_coef = float(cfg.get("weight_decay_coef", 3e-4))
        self.logit_weight_decay_coef = float(cfg.get("logit_weight_decay_coef", 0.04))
        self.discriminator = Discriminator(
            input_segment=input_segment,
            hidden_sizes=list(cfg.get("hidden_sizes", [1024, 512])),
            nonlinearity=str(cfg.get("nonlinearity", "ReLU")),
        ).to(device)
        self.optimizer = optim.AdamW(
            self.discriminator.parameters(),
            lr=float(cfg.get("learning_rate", 1e-4)),
            betas=tuple(cfg.get("betas", [0.9, 0.999])),
            weight_decay=float(cfg.get("optimizer_weight_decay", 0.01)),
        )

    @torch.no_grad()
    def reward(self, actor_states: torch.Tensor) -> torch.Tensor:
        logits = self.discriminator(actor_states.to(self.device)).squeeze(-1)
        if self.reward_type == "quad":
            return torch.clamp(1.0 - 0.25 * (logits - 1.0).square(), min=0.0)
        if self.reward_type == "log":
            probability = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
            return -torch.log1p(-probability)
        if self.reward_type == "wasserstein":
            return logits
        raise ValueError(f"Unsupported AMP discriminator reward type: {self.reward_type}")

    def update(self, actor_states: torch.Tensor, reference_states: torch.Tensor) -> dict[str, float]:
        actor_states = actor_states.detach().to(self.device).requires_grad_(True)
        reference_states = reference_states.detach().to(self.device).requires_grad_(True)
        combined = torch.cat([actor_states, reference_states], dim=0)
        logits = self.discriminator(combined)
        actor_logits, reference_logits = logits.chunk(2, dim=0)
        if self.loss_type == "MSELoss":
            actor_loss = nn.functional.mse_loss(actor_logits, -torch.ones_like(actor_logits))
            reference_loss = nn.functional.mse_loss(reference_logits, torch.ones_like(reference_logits))
        elif self.loss_type == "BCEWithLogitsLoss":
            actor_loss = nn.functional.binary_cross_entropy_with_logits(actor_logits, torch.zeros_like(actor_logits))
            reference_loss = nn.functional.binary_cross_entropy_with_logits(
                reference_logits, torch.ones_like(reference_logits)
            )
        elif self.loss_type == "WassersteinLoss":
            actor_loss, reference_loss = actor_logits.mean(), -reference_logits.mean()
        else:
            raise ValueError(f"Unsupported AMP discriminator loss: {self.loss_type}")
        discriminator_loss = 0.5 * (actor_loss + reference_loss)

        gradient_penalty = torch.zeros((), device=self.device)
        if self.gradient_penalty_coef > 0:
            gradient = torch.autograd.grad(
                outputs=logits,
                inputs=combined,
                grad_outputs=torch.ones_like(logits),
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            gradient_penalty = gradient.norm(2, dim=1).square().mean()
        weight_decay = sum(parameter.square().sum() for parameter in self.discriminator.parameters())
        logit_weight_decay = self.discriminator.logit_layer_weights().square().sum()
        total_loss = (
            discriminator_loss
            + self.gradient_penalty_coef * gradient_penalty
            + self.weight_decay_coef * weight_decay
            + self.logit_weight_decay_coef * logit_weight_decay
        )
        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        self.optimizer.step()
        return {
            "discriminator_loss": float(discriminator_loss.detach()),
            "discriminator_gradient_penalty": float(gradient_penalty.detach()),
            "discriminator_actor": float(actor_logits.mean().detach()),
            "discriminator_reference": float(reference_logits.mean().detach()),
        }

    def state_dict(self) -> dict[str, Any]:
        return {"model": self.discriminator.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.discriminator.load_state_dict(state_dict["model"])
        self.optimizer.load_state_dict(state_dict["optimizer"])


class FlashSACRunner:
    """Train FlashSAC directly against an ``InstinctRlVecEnvWrapper``."""

    def __init__(self, env: VecEnv, train_cfg: dict[str, Any], log_dir: str | None = None, device: str = "cpu"):
        self.cfg = train_cfg
        self.env = env
        self.device = torch.device(device)
        self.log_dir = log_dir
        self.writer: SummaryWriter | None = None
        self.current_learning_iteration = 0
        self.total_timesteps = 0
        self.git_status_repos: list[str] = []

        if env.num_rewards != 1:
            raise ValueError(
                f"FlashSAC currently requires one scalar reward group, received {env.num_rewards}."
            )
        obs_format = env.get_obs_format()
        self.obs_format = obs_format
        self.observation_log_interval = max(
            int(train_cfg.get("observation_log_interval", 100)), 1
        )
        obs_dim = _flat_size(obs_format["policy"])
        critic_obs_dim = _flat_size(obs_format.get("critic", obs_format["policy"]))
        algorithm_cfg = dict(train_cfg["algorithm"])
        network_cfg = dict(train_cfg["network"])
        action_output_clip_min = network_cfg.pop("action_output_clip_min", None)
        action_output_clip_max = network_cfg.pop("action_output_clip_max", None)
        if (action_output_clip_min is None) != (action_output_clip_max is None):
            raise ValueError(
                "FlashSAC network config must provide both action_output_clip_min "
                "and action_output_clip_max"
            )
        self.learner = FlashSACLearner(
            obs_dim=obs_dim,
            action_dim=env.num_actions,
            critic_obs_dim=critic_obs_dim,
            device=device,
            actor_obs_segments=obs_format["policy"],
            critic_obs_segments=obs_format.get("critic", obs_format["policy"]),
            **network_cfg,
            **algorithm_cfg,
        )
        if action_output_clip_min is not None:
            if len(action_output_clip_min) != env.num_actions:
                raise ValueError(
                    "FlashSAC action_output_clip_min must contain one value per action: "
                    f"expected {env.num_actions}, got {len(action_output_clip_min)}"
                )
            if len(action_output_clip_max) != env.num_actions:
                raise ValueError(
                    "FlashSAC action_output_clip_max must contain one value per action: "
                    f"expected {env.num_actions}, got {len(action_output_clip_max)}"
                )
            self.action_output_clip_min = torch.tensor(
                action_output_clip_min,
                device=self.device,
                dtype=torch.float32,
            )
            self.action_output_clip_max = torch.tensor(
                action_output_clip_max,
                device=self.device,
                dtype=torch.float32,
            )
            if torch.any(self.action_output_clip_min >= self.action_output_clip_max):
                raise ValueError(
                    "Each FlashSAC action output lower bound must be below its upper bound"
                )
        else:
            self.action_output_clip_min = None
            self.action_output_clip_max = None
        actor_encoder = self.learner.actor.observation_encoder
        critic_encoder = self.learner.critic.observation_encoder
        if actor_encoder is not None or critic_encoder is not None:
            actor_encoded_dim = actor_encoder.numel_output if actor_encoder is not None else obs_dim
            critic_encoded_dim = (
                critic_encoder.numel_output if critic_encoder is not None else critic_obs_dim
            )
            print(
                "[INFO] FlashSAC observation encoders: "
                f"actor {obs_dim:,}->{actor_encoded_dim:,}, "
                f"critic {critic_obs_dim:,}->{critic_encoded_dim:,}."
            )

        amp_cfg = dict(train_cfg.get("amp", {}))
        amp_enabled = bool(amp_cfg.get("enabled", False))
        self.amp: AmpDiscriminatorTrainer | None = None
        amp_state_dim = 0
        if amp_enabled:
            if "amp_policy" not in obs_format or "amp_reference" not in obs_format:
                raise ValueError("AMP FlashSAC requires amp_policy and amp_reference observation groups")
            amp_state_dim = _flat_size(obs_format["amp_policy"])
            reference_dim = _flat_size(obs_format["amp_reference"])
            if amp_state_dim != reference_dim:
                raise ValueError(
                    f"AMP policy/reference dimensions differ: {amp_state_dim} != {reference_dim}"
                )
            self.amp = AmpDiscriminatorTrainer(obs_format["amp_policy"], amp_cfg, self.device)
        self.amp_reward_coef = self.amp.reward_coef if self.amp is not None else 0.0

        replay_device_name = str(train_cfg.get("replay_device", "cuda"))
        storage_device = self.device if replay_device_name == "cuda" else torch.device(replay_device_name)
        dtype_name = str(train_cfg.get("replay_dtype", "float16"))
        if dtype_name not in {"float16", "float32"}:
            raise ValueError("FlashSAC replay_dtype must be float16 or float32")
        storage_dtype = torch.float16 if dtype_name == "float16" else torch.float32
        replay_steps = int(train_cfg["replay_buffer_steps"])
        self.replay = FlashSACReplayBuffer(
            capacity=replay_steps * env.num_envs,
            obs_dim=obs_dim,
            critic_obs_dim=critic_obs_dim,
            action_dim=env.num_actions,
            storage_device=storage_device,
            storage_dtype=storage_dtype,
            amp_state_dim=amp_state_dim,
        )
        self.batch_size = int(train_cfg["batch_size"])
        self.learning_starts = int(train_cfg["learning_starts"])
        self.updates_per_step = int(train_cfg["updates_per_step"])
        self.policy_frequency = int(train_cfg["policy_frequency"])
        self.save_interval = int(train_cfg["save_interval"])
        self.log_interval = int(train_cfg.get("log_interval", 10))
        threshold = max(self.batch_size, self.learning_starts * env.num_envs)
        if threshold > self.replay.capacity:
            raise ValueError(
                "FlashSAC cannot reach its learning threshold: "
                f"max(batch_size, learning_starts*num_envs)={threshold} exceeds replay capacity "
                f"{self.replay.capacity}."
            )
        print(
            f"[INFO] FlashSAC replay: {self.replay.capacity:,} transitions, "
            f"{self.replay.allocated_bytes / 2**20:.1f} MiB on {storage_device} ({dtype_name})."
        )
        self.training_logger = FlashSACLiveLogger(
            max_iterations=int(train_cfg.get("max_iterations", 0)),
            num_envs=env.num_envs,
            env_name=str(train_cfg.get("experiment_name", "InstinctLab")),
            amp_reward_coef=self.amp_reward_coef,
            amp_enabled=self.amp is not None,
            enabled=bool(train_cfg.get("rich_logging", True)),
            refresh_per_second=float(train_cfg.get("log_refresh_rate", 4.0)),
            alternate_screen=bool(train_cfg.get("log_alternate_screen", True)),
        )

        _, _ = self.env.reset()

    def add_git_repo_to_log(self, repo_path: str) -> None:
        self.git_status_repos.append(repo_path)

    def _combined_reward(
        self, env_reward: torch.Tensor, amp_actor: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.amp is None:
            zeros = torch.zeros_like(env_reward)
            return env_reward, zeros
        if amp_actor is None:
            raise ValueError("AMP state missing while computing FlashSAC reward")
        style_reward = self.amp.reward(amp_actor)
        return env_reward + self.amp.reward_coef * style_reward, style_reward

    def _prepare_batch_reward(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        if self.amp is None:
            return {}
        amp_metrics = self.amp.update(batch["amp_actor"], batch["amp_reference"])
        with torch.no_grad():
            style_reward = self.amp.reward(batch["amp_actor"])
            batch["rewards"] = batch["rewards"] + self.amp.reward_coef * style_reward
        amp_metrics["discriminator_reward"] = float(style_reward.mean())
        return amp_metrics

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if self.log_dir is not None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs, extras = self.env.get_observations()
        obs = obs.to(self.device)
        critic_obs = extras["observations"].get("critic", obs).to(self.device)
        previous_dones = torch.zeros(self.env.num_envs, device=self.device)
        episode_reward = torch.zeros(self.env.num_envs, device=self.device)
        episode_style_reward = torch.zeros_like(episode_reward)
        episode_length = torch.zeros_like(episode_reward)
        reward_history: deque[float] = deque(maxlen=100)
        style_history: deque[float] = deque(maxlen=100)
        length_history: deque[float] = deque(maxlen=100)
        completed_episodes = 0
        start_iteration = self.current_learning_iteration
        target_iteration = start_iteration + num_learning_iterations
        print("[INFO] FlashSAC initialization done, start learning.")
        self.training_logger.start(start_iteration=start_iteration, max_iterations=target_iteration)

        while self.current_learning_iteration < target_iteration:
            iteration_start = time.perf_counter()
            with torch.no_grad():
                actor_obs = self.learner.normalize_actor_observation(obs)
                actions = self.learner.actor.explore(actor_obs, dones=previous_dones)
                next_obs, rewards, dones, infos = self.env.step(actions)
                next_obs = next_obs.to(self.device)
                next_critic_obs = infos["observations"].get("critic", next_obs).to(self.device)
                rewards = rewards.to(self.device)
                if rewards.ndim != 2 or rewards.shape[1] != 1:
                    raise ValueError(f"FlashSAC expected rewards shaped [N, 1], got {tuple(rewards.shape)}")
                env_reward = rewards[:, 0]
                dones = dones.to(self.device, dtype=torch.float32)
                time_outs = infos.get("time_outs", torch.zeros_like(dones)).to(
                    self.device, dtype=torch.float32
                )
                amp_actor = infos["observations"].get("amp_policy")
                amp_reference = infos["observations"].get("amp_reference")
                if amp_actor is not None:
                    amp_actor = amp_actor.to(self.device)
                if amp_reference is not None:
                    amp_reference = amp_reference.to(self.device)
                combined_reward, style_reward = self._combined_reward(env_reward, amp_actor)

                # Isaac Lab auto-resets before returning observations and does not
                # expose the terminal observation.  Timeouts are therefore stored
                # as terminal rows (truncated=0) to prevent cross-episode bootstrap.
                replay_truncated = torch.zeros_like(time_outs)
                self.replay.add(
                    obs,
                    actions,
                    env_reward,
                    next_obs,
                    dones,
                    replay_truncated,
                    critic_obs,
                    next_critic_obs,
                    amp_actor,
                    amp_reference,
                )
                self.learner.update_reward_stats(combined_reward, dones)
                episode_reward.add_(combined_reward)
                episode_style_reward.add_(style_reward)
                episode_length.add_(1)
                done_ids = (dones > 0).nonzero(as_tuple=False).squeeze(-1)
                if done_ids.numel() > 0:
                    completed_episodes += int(done_ids.numel())
                    reward_history.extend(episode_reward[done_ids].cpu().tolist())
                    style_history.extend(episode_style_reward[done_ids].cpu().tolist())
                    length_history.extend(episode_length[done_ids].cpu().tolist())
                    episode_reward[done_ids] = 0
                    episode_style_reward[done_ids] = 0
                    episode_length[done_ids] = 0
                obs, critic_obs, previous_dones = next_obs, next_critic_obs, dones
                self.total_timesteps += self.env.num_envs
            collection_time = time.perf_counter() - iteration_start

            metrics: dict[str, list[float]] = defaultdict(list)
            learn_start = time.perf_counter()
            learning_threshold = max(self.batch_size, self.learning_starts * self.env.num_envs)
            if self.replay.size >= learning_threshold:
                for update_index in range(self.updates_per_step):
                    # Sample one update at a time.  Materializing all UTD updates as
                    # one float32 batch is prohibitively expensive for image-based
                    # observations: with 2048 environments, batch_size=512 and
                    # updates_per_step=16 it temporarily stages 8192 transitions on
                    # top of the GPU replay buffer and Isaac simulation state.
                    # Independent per-update sampling preserves the SAC update/data
                    # ratio while keeping peak staging memory proportional to one
                    # batch instead of updates_per_step batches.
                    batch = self.replay.sample(self.batch_size, self.device)
                    for key, value in self._prepare_batch_reward(batch).items():
                        metrics[key].append(value)
                    for key, value in self.learner.update_critic(batch).items():
                        metrics[key].append(value)
                    if update_index % self.policy_frequency == 0:
                        for key, value in self.learner.update_actor(batch).items():
                            metrics[key].append(value)
                    self.learner.soft_update_target()
                self.learner.update_count += 1
            learn_time = time.perf_counter() - learn_start
            self.current_learning_iteration += 1

            averaged_metrics = {key: statistics.mean(values) for key, values in metrics.items() if values}
            write_backend = self.current_learning_iteration % self.log_interval == 0
            if self.training_logger.live_enabled or write_backend:
                instant_rewards, reward_terms = self._collect_reward_snapshot(
                    env_reward, style_reward, combined_reward
                )
                self._log(
                    averaged_metrics,
                    reward_history,
                    style_history,
                    length_history,
                    completed_episodes,
                    instant_rewards,
                    reward_terms,
                    collection_time,
                    learn_time,
                    infos,
                    write_backend=write_backend,
                )
                if (
                    write_backend
                    and self.current_learning_iteration % self.observation_log_interval == 0
                ):
                    self._log_observation_statistics(obs, critic_obs)
            if (
                self.log_dir is not None
                and self.current_learning_iteration % self.save_interval == 0
                and self.current_learning_iteration > start_iteration
            ):
                self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))
        self.training_logger.stop()
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()

    def _collect_reward_snapshot(
        self,
        env_reward: torch.Tensor,
        style_reward: torch.Tensor,
        combined_reward: torch.Tensor,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Reduce all live reward values on device and transfer them once."""
        summary = torch.stack(
            (env_reward.mean(), style_reward.mean(), combined_reward.mean()), dim=0
        ).detach()
        term_names: list[str] = []
        term_values = torch.empty(0, dtype=summary.dtype, device=summary.device)
        getter = getattr(self.env, "get_reward_term_means", None)
        if getter is not None:
            term_names, term_values = getter()
            term_values = term_values.detach().to(device=summary.device, dtype=summary.dtype)

        values = torch.cat((summary, term_values), dim=0).float().cpu().tolist()
        step_env, step_style, step_combined = values[:3]
        instant_rewards = {
            "environment": step_env,
            "style": step_style,
            "weighted_style": self.amp_reward_coef * step_style,
            "combined": step_combined,
        }
        reward_terms = dict(zip(term_names, values[3:]))
        return instant_rewards, reward_terms

    def _log(
        self,
        metrics: dict[str, float],
        reward_history: deque[float],
        style_history: deque[float],
        length_history: deque[float],
        completed_episodes: int,
        instant_rewards: dict[str, float],
        reward_terms: dict[str, float],
        collection_time: float,
        learn_time: float,
        infos: dict[str, Any],
        *,
        write_backend: bool,
    ) -> None:
        iteration = self.current_learning_iteration
        total_time = max(collection_time + learn_time, 1e-6)
        fps = int(self.env.num_envs / total_time)
        mean_reward = statistics.mean(reward_history) if reward_history else 0.0
        mean_style = statistics.mean(style_history) if style_history else 0.0
        mean_length = statistics.mean(length_history) if length_history else 0.0
        self.training_logger.update(
            FlashSACLogSnapshot(
                iteration=iteration,
                total_timesteps=self.total_timesteps,
                fps=fps,
                replay_size=self.replay.size,
                replay_capacity=self.replay.capacity,
                completed_episodes=completed_episodes,
                episode_reward=mean_reward,
                episode_style_reward=mean_style,
                episode_length=mean_length,
                step_env_reward=instant_rewards["environment"],
                step_style_reward=instant_rewards["style"],
                step_weighted_style_reward=instant_rewards["weighted_style"],
                step_combined_reward=instant_rewards["combined"],
                collection_time=collection_time,
                learning_time=learn_time,
                metrics=metrics,
                reward_terms=reward_terms,
            ),
            print_fallback=write_backend,
        )
        if not write_backend or self.writer is None:
            return
        self.writer.add_scalar("Train/mean_episode_reward", mean_reward, iteration)
        self.writer.add_scalar("Train/mean_episode_style_reward", mean_style, iteration)
        self.writer.add_scalar("Train/mean_episode_length", mean_length, iteration)
        self.writer.add_scalar("Train/completed_episodes", completed_episodes, iteration)
        self.writer.add_scalar("Reward/step_environment", instant_rewards["environment"], iteration)
        self.writer.add_scalar("Reward/step_style_raw", instant_rewards["style"], iteration)
        self.writer.add_scalar("Reward/step_style_weighted", instant_rewards["weighted_style"], iteration)
        self.writer.add_scalar("Reward/step_combined", instant_rewards["combined"], iteration)
        self.writer.add_scalar("Train/replay_size", self.replay.size, iteration)
        self.writer.add_scalar("Perf/fps", fps, iteration)
        self.writer.add_scalar("Perf/collection_time", collection_time, iteration)
        self.writer.add_scalar("Perf/learning_time", learn_time, iteration)
        for key, value in metrics.items():
            if key.startswith("exploration_"):
                self.writer.add_scalar(
                    f"Exploration/{key.removeprefix('exploration_')}", value, iteration
                )
            else:
                self.writer.add_scalar(f"Loss/{key}", value, iteration)
        for key, value in reward_terms.items():
            if math.isfinite(value):
                self.writer.add_scalar(f"RewardTerms/{key}", value, iteration)
        for category in ("step", "log"):
            for key, value in infos.get(category, {}).items():
                if isinstance(value, torch.Tensor) and value.numel() > 0:
                    mean_value = value.float().mean()
                    if torch.isfinite(mean_value):
                        self.writer.add_scalar(f"Environment/{key}", float(mean_value), iteration)
                elif isinstance(value, (int, float)) and math.isfinite(value):
                    # Isaac Lab's curriculum manager converts scalar tensors to
                    # Python numbers in ``reset()``.  Ignoring those values hid
                    # terrain-level progression in the historical FlashSAC run,
                    # making a harder curriculum look like policy divergence.
                    self.writer.add_scalar(f"Environment/{key}", value, iteration)

    @torch.no_grad()
    def _log_observation_statistics(
        self, policy_obs: torch.Tensor, critic_obs: torch.Tensor
    ) -> None:
        """Log per-term input scales without retaining full observation batches."""
        if self.writer is None:
            return
        iteration = self.current_learning_iteration
        observation_groups = {
            "policy": policy_obs,
            "critic": critic_obs,
        }
        for group_name, observations in observation_groups.items():
            offset = 0
            for term_name, shape in self.obs_format[group_name].items():
                width = math.prod(shape)
                values = observations[:, offset : offset + width].float()
                offset += width
                finite = torch.isfinite(values)
                finite_fraction = finite.float().mean()
                if bool(finite.all()):
                    finite_values = values
                else:
                    finite_values = values[finite]

                prefix = f"Observation/{group_name}/{term_name}"
                self.writer.add_scalar(
                    f"{prefix}/nonfinite_fraction",
                    float(1.0 - finite_fraction),
                    iteration,
                )
                if finite_values.numel() == 0:
                    continue
                self.writer.add_scalar(f"{prefix}/mean", float(finite_values.mean()), iteration)
                self.writer.add_scalar(
                    f"{prefix}/std",
                    float(finite_values.std(unbiased=False)),
                    iteration,
                )
                self.writer.add_scalar(
                    f"{prefix}/abs_max",
                    float(finite_values.abs().max()),
                    iteration,
                )

        # The spatial encoder can create a scale mismatch even when the raw
        # depth image is already in [0, 1].  Its output feeds these BatchNorm
        # layers, so their running statistics are a cheap proxy for the true
        # post-encoder scale seen by the FlashSAC blocks.
        for network_name, network in (
            ("actor", self.learner.actor),
            ("critic", self.learner.critic),
        ):
            normalizer = network.embedder.norm
            running_mean = normalizer.running_mean.float()
            running_std = normalizer.running_var.float().clamp_min(0.0).sqrt()
            prefix = f"Observation/{network_name}_encoded"
            self.writer.add_scalar(
                f"{prefix}/mean_abs_max", float(running_mean.abs().max()), iteration
            )
            self.writer.add_scalar(f"{prefix}/std_max", float(running_std.max()), iteration)
            self.writer.add_scalar(f"{prefix}/std_min", float(running_std.min()), iteration)

        terrain_getter = getattr(self.env, "get_terrain_diagnostics", None)
        if terrain_getter is not None:
            for key, value in terrain_getter().items():
                scalar = value.float().mean()
                if torch.isfinite(scalar):
                    self.writer.add_scalar(f"Terrain/{key}", float(scalar), iteration)

        safety_getter = getattr(self.env, "get_joint_safety_diagnostics", None)
        if safety_getter is not None:
            for key, value in safety_getter().items():
                scalar = value.float().mean()
                if torch.isfinite(scalar):
                    self.writer.add_scalar(f"Safety/{key}", float(scalar), iteration)

    def save(self, path: str, infos: Any | None = None) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "flash_sac": self.learner.state_dict(),
            "amp": self.amp.state_dict() if self.amp is not None else None,
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        torch.save(state, path)

    def load(self, path: str) -> Any | None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.learner.load_state_dict(state["flash_sac"])
        if self.amp is not None and state.get("amp") is not None:
            self.amp.load_state_dict(state["amp"])
        self.current_learning_iteration = int(state.get("iter", 0))
        return state.get("infos")

    def get_inference_policy(self, device: str | None = None):
        inference_device = torch.device(device) if device is not None else self.device
        self.learner.actor.to(inference_device)
        self.learner.actor.eval()

        def policy(obs: torch.Tensor) -> torch.Tensor:
            normalized = self.learner.normalize_actor_observation(obs.to(inference_device))
            actions = self.learner.actor.act_inference(normalized)
            if self.action_output_clip_min is not None:
                actions = torch.clamp(
                    actions,
                    min=self.action_output_clip_min.to(inference_device),
                    max=self.action_output_clip_max.to(inference_device),
                )
            return actions

        return policy

    def export_policy_as_onnx(self, observations: torch.Tensor, path: str) -> None:
        """Export the deterministic actor as a portable ONNX policy graph."""
        from .export import export_flash_sac_policy

        export_flash_sac_policy(
            self.learner,
            observations,
            path,
            self.action_output_clip_min,
            self.action_output_clip_max,
        )
