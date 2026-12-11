# SPDX-License-Identifier: Apache-2.0

"""FlashSAC learner adapted from UniLab (Apache-2.0).

The asynchronous UniLab environment/runner contract is intentionally not
copied.  This learner is driven by InstinctLab's synchronous vector runner.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn
import torch.optim as optim

from .network import FlashSACActor, FlashSACDoubleCritic, FlashSACTemperature
from .update import build_lr_lambda, resolve_target_entropy, select_min_q_log_probs


class EmpiricalNormalization(nn.Module):
    """Running observation normalization used when explicitly enabled."""

    def __init__(self, shape: int, device: torch.device, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("_mean", torch.zeros(1, shape, device=device))
        self.register_buffer("_var", torch.ones(1, shape, device=device))
        self.register_buffer("_std", torch.ones(1, shape, device=device))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long, device=device))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_size = x.shape[0]
        batch_mean = x.mean(dim=0, keepdim=True)
        batch_var = x.var(dim=0, keepdim=True, unbiased=False)
        new_count = self.count + batch_size
        delta = batch_mean - self._mean
        self._mean.add_(delta * (batch_size / new_count))
        delta2 = batch_mean - self._mean
        m2 = self._var * self.count + batch_var * batch_size
        m2.add_(delta2.square() * (self.count * batch_size / new_count))
        self._var.copy_(m2 / new_count)
        self._std.copy_(self._var.sqrt())
        self.count.copy_(new_count)

    def forward(self, x: torch.Tensor, update: bool = True) -> torch.Tensor:
        if self.training and update:
            self.update(x)
        return (x - self._mean) / (self._std + self.eps)


@dataclass
class RunningMeanStd:
    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    @classmethod
    def create(cls, device: torch.device) -> "RunningMeanStd":
        return cls(
            mean=torch.zeros(1, device=device),
            var=torch.ones(1, device=device),
            count=torch.tensor(1e-4, device=device),
        )

    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1).to(dtype=torch.float32)
        if x.numel() == 0:
            return
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
        batch_count = torch.tensor(float(x.numel()), device=x.device)
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        correction = delta.square() * self.count * batch_count / total_count
        new_var = (self.var * self.count + batch_var * batch_count + correction) / total_count
        self.mean, self.var, self.count = new_mean, new_var, total_count

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.mean = state_dict["mean"]
        self.var = state_dict["var"]
        self.count = state_dict["count"]


class RewardNormalizer:
    """Adaptive reward scaling using discounted-return statistics."""

    def __init__(self, gamma: float, g_max: float, device: torch.device, eps: float = 1e-8):
        self.gamma = gamma
        self.g_max = g_max
        self.eps = eps
        self.device = device
        self.rms = RunningMeanStd.create(device)
        self.g_r = torch.zeros(0, device=device)
        self.g_r_max = torch.tensor(0.0, device=device)

    def update_from_transitions(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        rewards = rewards.to(device=self.device, dtype=torch.float32)
        dones = dones.to(device=self.device, dtype=torch.float32)
        if rewards.ndim == 1:
            rewards = rewards.unsqueeze(0)
            dones = dones.unsqueeze(0)
        if rewards.numel() == 0:
            return
        num_envs = int(rewards.shape[-1])
        if self.g_r.shape != (num_envs,):
            self.g_r = torch.zeros(num_envs, device=self.device)
        done = dones.clamp(0.0, 1.0)
        for step in range(rewards.shape[0]):
            self.g_r = self.gamma * (1.0 - done[step]) * self.g_r + rewards[step]
            self.g_r_max = torch.maximum(self.g_r_max, self.g_r.abs().max())
            self.rms.update(self.g_r)

    def normalize(self, rewards: torch.Tensor) -> torch.Tensor:
        denominator = torch.maximum(
            torch.sqrt(self.rms.var + self.eps), self.g_r_max / max(self.g_max, self.eps)
        )
        return rewards / denominator

    def state_dict(self) -> dict[str, Any]:
        return {"rms": self.rms.state_dict(), "g_r": self.g_r, "g_r_max": self.g_r_max}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.rms.load_state_dict(state_dict["rms"])
        self.g_r = state_dict["g_r"]
        self.g_r_max = state_dict["g_r_max"]


class FlashSACLearner:
    """Block actor + categorical double-critic Soft Actor-Critic learner."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        critic_obs_dim: int,
        device: str = "cpu",
        gamma: float = 0.99,
        tau: float = 0.01,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        actor_hidden_dim: int = 128,
        critic_hidden_dim: int = 256,
        actor_num_blocks: int = 2,
        critic_num_blocks: int = 2,
        num_atoms: int = 101,
        critic_min_v: float = -5.0,
        critic_max_v: float = 5.0,
        temp_initial_value: float = 0.01,
        temp_target_sigma: float = 0.15,
        temp_target_sigma_end: float | None = None,
        temp_target_sigma_anneal_start: int = 0,
        temp_target_sigma_anneal_end: int = 0,
        temp_target_entropy: float | None = None,
        actor_bc_alpha: float = 0.0,
        actor_noise_zeta_mu: float = 2.0,
        actor_noise_zeta_max: int = 16,
        learning_rate_init: float = 3e-4,
        learning_rate_peak: float = 3e-4,
        learning_rate_end: float = 1.5e-4,
        learning_rate_warmup_steps: int = 0,
        learning_rate_decay_steps: int = 500000,
        normalize_reward: bool = True,
        normalized_g_max: float = 5.0,
        obs_normalization: bool = False,
        use_amp: bool = False,
        amp_dtype: str = "auto",
        use_compile: bool = False,
        actor_obs_segments: dict[str, tuple[int, ...]] | None = None,
        critic_obs_segments: dict[str, tuple[int, ...]] | None = None,
        actor_encoder_configs: dict[str, dict] | None = None,
        critic_encoder_configs: dict[str, dict] | None = None,
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.actor_bc_alpha = actor_bc_alpha
        self.obs_dim = obs_dim
        self.critic_obs_dim = critic_obs_dim
        self.action_dim = action_dim
        self.update_count = 0
        self.use_amp = bool(use_amp and self.device.type in ("cuda", "xpu"))
        self._amp_dtype = self._resolve_amp_dtype(amp_dtype)

        self.actor = FlashSACActor(
            actor_num_blocks,
            obs_dim,
            actor_hidden_dim,
            action_dim,
            actor_noise_zeta_mu,
            actor_noise_zeta_max,
            self.device,
            observation_segments=actor_obs_segments,
            encoder_configs=actor_encoder_configs,
        )
        self.critic = FlashSACDoubleCritic(
            critic_num_blocks,
            critic_obs_dim + action_dim,
            critic_hidden_dim,
            num_atoms,
            critic_min_v,
            critic_max_v,
            device=self.device,
            observation_segments=critic_obs_segments,
            encoder_configs=critic_encoder_configs,
        )
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.target_critic.eval()
        self.temperature = FlashSACTemperature(temp_initial_value).to(self.device)
        if temp_target_sigma <= 0.0:
            raise ValueError("temp_target_sigma must be positive")
        if temp_target_sigma_end is not None and temp_target_sigma_end <= 0.0:
            raise ValueError("temp_target_sigma_end must be positive when configured")
        if temp_target_sigma_anneal_start < 0:
            raise ValueError("temp_target_sigma_anneal_start must be non-negative")
        if temp_target_sigma_anneal_end < temp_target_sigma_anneal_start:
            raise ValueError(
                "temp_target_sigma_anneal_end must be greater than or equal to "
                "temp_target_sigma_anneal_start"
            )
        self.temp_target_sigma = float(temp_target_sigma)
        self.temp_target_sigma_end = float(
            temp_target_sigma if temp_target_sigma_end is None else temp_target_sigma_end
        )
        self.temp_target_sigma_anneal_start = int(temp_target_sigma_anneal_start)
        self.temp_target_sigma_anneal_end = int(temp_target_sigma_anneal_end)
        self.fixed_target_entropy = (
            None if temp_target_entropy is None else float(temp_target_entropy)
        )
        self.current_target_sigma = self.temp_target_sigma
        self.target_entropy = self._scheduled_target_entropy()
        self.obs_normalizer: EmpiricalNormalization | nn.Identity = (
            EmpiricalNormalization(obs_dim, self.device) if obs_normalization else nn.Identity()
        )
        self.reward_normalizer = (
            RewardNormalizer(gamma, normalized_g_max, self.device) if normalize_reward else None
        )

        self.scaler: Any | None = (
            torch.amp.GradScaler("cuda")
            if self.use_amp and self.device.type == "cuda" and self._amp_dtype == torch.float16
            else None
        )
        fused = self.device.type == "cuda"
        peak_lr = learning_rate_peak if learning_rate_peak > 0 else actor_lr
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=peak_lr, fused=fused)
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=learning_rate_peak if learning_rate_peak > 0 else critic_lr, fused=fused
        )
        self.temperature_optimizer = optim.Adam(self.temperature.parameters(), lr=peak_lr, fused=fused)
        scheduler_fn = build_lr_lambda(
            learning_rate_init,
            peak_lr,
            learning_rate_end,
            learning_rate_warmup_steps,
            learning_rate_decay_steps,
        )
        self.actor_scheduler = optim.lr_scheduler.LambdaLR(self.actor_optimizer, scheduler_fn)
        self.critic_scheduler = optim.lr_scheduler.LambdaLR(self.critic_optimizer, scheduler_fn)
        self.temperature_scheduler = optim.lr_scheduler.LambdaLR(self.temperature_optimizer, scheduler_fn)

        if use_compile and self.device.type == "cuda" and hasattr(torch, "compile"):
            compile_kwargs = {"options": {"triton.cudagraphs": False}}
            self.actor.get_mean_and_std = torch.compile(  # type: ignore[method-assign]
                self.actor.get_mean_and_std, **compile_kwargs
            )
            self._critic_loss_tensors = torch.compile(  # type: ignore[method-assign]
                self._critic_loss_tensors, **compile_kwargs
            )
            self._actor_loss_tensors = torch.compile(  # type: ignore[method-assign]
                self._actor_loss_tensors, **compile_kwargs
            )

    @staticmethod
    def _resolve_amp_dtype(amp_dtype: str) -> torch.dtype:
        normalized = amp_dtype.lower()
        if normalized == "auto" or normalized == "bf16":
            return torch.bfloat16
        if normalized == "fp16":
            return torch.float16
        raise ValueError("FlashSAC amp_dtype must be one of: auto, fp16, bf16")

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=self._amp_dtype, enabled=self.use_amp)

    def _maybe_normalize_obs(self, obs: torch.Tensor, *, update: bool) -> torch.Tensor:
        if isinstance(self.obs_normalizer, nn.Identity):
            return obs
        return cast(torch.Tensor, self.obs_normalizer(obs, update=update))

    def normalize_actor_observation(self, obs: torch.Tensor) -> torch.Tensor:
        return self._maybe_normalize_obs(obs, update=False)

    def update_reward_stats(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        if self.reward_normalizer is not None:
            self.reward_normalizer.update_from_transitions(rewards, dones)

    @staticmethod
    def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(requires_grad)

    def _critic_loss_tensors(
        self,
        next_q_values: torch.Tensor,
        next_q_log_probs_full: torch.Tensor,
        support: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        actor_entropy: torch.Tensor,
        pred_log_probs: torch.Tensor,
    ) -> torch.Tensor:
        next_q_log_probs = select_min_q_log_probs(next_q_values, next_q_log_probs_full)
        batch_size, num_bins = next_q_log_probs.shape
        support_view = support.view(1, -1)
        rewards = rewards.view(-1, 1)
        dones = dones.view(-1, 1)
        truncated = truncated.view(-1, 1)
        actor_entropy = actor_entropy.view(-1, 1)
        bootstrap = torch.clamp(1.0 - dones + truncated, 0.0, 1.0)
        support_min, support_max = support_view.min(), support_view.max()
        target_values = rewards + bootstrap * self.gamma * (support_view - actor_entropy)
        target_values = target_values.clamp(support_min, support_max)
        bin_width = torch.clamp(support_view[0, 1] - support_view[0, 0], min=1e-8)
        offsets = (target_values - support_min) / bin_width
        lower = torch.floor(offsets).long().clamp(0, num_bins - 1)
        upper = torch.ceil(offsets).long().clamp(0, num_bins - 1)
        fraction = offsets - lower.float()
        probs = next_q_log_probs.exp()
        target_probs = torch.zeros(batch_size, num_bins, dtype=probs.dtype, device=probs.device)
        target_probs.scatter_add_(1, lower, probs * (1.0 - fraction))
        target_probs.scatter_add_(1, upper, probs * fraction)
        return cast(torch.Tensor, -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1).mean())

    def _actor_loss_tensors(
        self,
        log_probs: torch.Tensor,
        q_values: torch.Tensor,
        actions: torch.Tensor,
        replay_actions: torch.Tensor,
        temperature: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        min_q = torch.min(q_values[0], q_values[1])
        actor_loss = (temperature.detach() * log_probs - min_q).mean()
        if self.actor_bc_alpha > 0:
            bc_loss = torch.mean((actions - replay_actions).square())
            actor_loss = actor_loss + self.actor_bc_alpha * min_q.abs().mean().detach() * bc_loss
        return actor_loss, -log_probs.detach().mean()

    def _scheduled_target_entropy(self) -> float:
        """Return the entropy target for the current environment iteration.

        ``update_count`` advances once per collected simulator step, rather
        than once per gradient mini-batch.  This keeps the schedule invariant
        to ``updates_per_step`` and makes its configured boundaries line up
        with the iteration axis shown in training logs.
        """

        if self.fixed_target_entropy is not None:
            return self.fixed_target_entropy
        start = self.temp_target_sigma_anneal_start
        end = self.temp_target_sigma_anneal_end
        if end <= start:
            progress = 1.0 if self.update_count >= end else 0.0
        else:
            progress = min(max((self.update_count - start) / float(end - start), 0.0), 1.0)
        self.current_target_sigma = self.temp_target_sigma + progress * (
            self.temp_target_sigma_end - self.temp_target_sigma
        )
        return resolve_target_entropy(self.action_dim, self.current_target_sigma, None)

    def update_critic(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = self._maybe_normalize_obs(batch["obs"].to(self.device), update=True)
        next_obs = self._maybe_normalize_obs(batch["next_obs"].to(self.device), update=False)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        dones = batch["dones"].to(self.device)
        truncated = batch["truncated"].to(self.device)
        critic_obs = batch["critic"].to(self.device)
        next_critic_obs = batch["next_critic"].to(self.device)
        if self.reward_normalizer is not None:
            rewards = self.reward_normalizer.normalize(rewards)

        with torch.no_grad(), self._autocast():
            next_actions, actor_info = self.actor(next_obs, training=False)
            actor_entropy = self.temperature().detach() * actor_info["log_prob"]
            # A bootstrap target must not depend on the other rows sampled in
            # the same replay batch.  In particular, evaluating the target
            # critic with ``training=True`` made every target depend on fresh
            # BatchNorm statistics and mutated the target network while it was
            # being queried.  Keep the target path fully in inference mode;
            # its running statistics are updated by ``soft_update_target``.
            next_q_values, next_q_info = self.target_critic(
                next_critic_obs, next_actions, training=False
            )
            next_q_log_probs = next_q_info["log_prob"]
            support = self.target_critic.predictor.support

        with self._autocast():
            _, pred_info = self.critic(critic_obs, actions, training=True)
            pred_log_probs = pred_info["log_prob"]
            critic_loss = self._critic_loss_tensors(
                next_q_values,
                next_q_log_probs,
                support,
                rewards,
                dones,
                truncated,
                actor_entropy,
                pred_log_probs,
            )
        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.scaler is not None:
            self.scaler.scale(critic_loss).backward()
            self.scaler.step(self.critic_optimizer)
            self.scaler.update()
        else:
            critic_loss.backward()
            self.critic_optimizer.step()
        self.critic_scheduler.step()
        self.critic.normalize_parameters()
        reward_scale_std = (
            torch.sqrt(self.reward_normalizer.rms.var) if self.reward_normalizer is not None else torch.ones(1)
        )
        return {"critic_loss": float(critic_loss.detach()), "reward_scale_std": float(reward_scale_std)}

    def update_actor(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = self._maybe_normalize_obs(batch["obs"].to(self.device), update=False)
        next_obs = self._maybe_normalize_obs(batch["next_obs"].to(self.device), update=False)
        replay_actions = batch["actions"].to(self.device)
        critic_obs = batch["critic"].to(self.device)
        with self._autocast():
            actions_all, info_all = self.actor(torch.cat([obs, next_obs], dim=0), training=True)
            actions = actions_all.chunk(2, dim=0)[0]
            log_probs = info_all["log_prob"].chunk(2, dim=0)[0]
            self._set_requires_grad(self.critic, False)
            q_values, _ = self.critic(critic_obs, actions, training=False)
            self._set_requires_grad(self.critic, True)
            actor_loss, entropy = self._actor_loss_tensors(
                log_probs, q_values, actions, replay_actions, self.temperature()
            )
        self.actor_optimizer.zero_grad(set_to_none=True)
        if self.scaler is not None:
            self.scaler.scale(actor_loss).backward()
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            actor_loss.backward()
            self.actor_optimizer.step()
        self.actor_scheduler.step()
        self.actor.normalize_parameters()

        self.target_entropy = self._scheduled_target_entropy()
        temperature = self.temperature()
        temperature_loss = temperature * (entropy - self.target_entropy)
        self.temperature_optimizer.zero_grad(set_to_none=True)
        temperature_loss.backward()
        self.temperature_optimizer.step()
        self.temperature_scheduler.step()
        return {
            "actor_loss": float(actor_loss.detach()),
            "actor_entropy": float(entropy.detach()),
            "temperature": float(temperature.detach()),
            "temperature_loss": float(temperature_loss.detach()),
            "exploration_target_sigma": self.current_target_sigma,
            "exploration_target_entropy": self.target_entropy,
        }

    def soft_update_target(self) -> None:
        with torch.no_grad():
            for target_parameter, parameter in zip(self.target_critic.parameters(), self.critic.parameters()):
                target_parameter.data.mul_(1.0 - self.tau).add_(parameter.data, alpha=self.tau)
            # ``parameters()`` excludes BatchNorm running statistics.  Leaving
            # those buffers behind either makes inference-mode targets stale or
            # forces target evaluation to use unstable per-batch statistics.
            # Track all floating-point buffers with the same EMA as the target
            # weights (and copy any discrete bookkeeping buffers exactly).
            critic_buffers = dict(self.critic.named_buffers())
            for name, target_buffer in self.target_critic.named_buffers():
                source_buffer = critic_buffers[name]
                if target_buffer.is_floating_point():
                    target_buffer.mul_(1.0 - self.tau).add_(source_buffer, alpha=self.tau)
                else:
                    target_buffer.copy_(source_buffer)

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "temperature": self.temperature.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "temperature_optimizer": self.temperature_optimizer.state_dict(),
            "actor_scheduler": self.actor_scheduler.state_dict(),
            "critic_scheduler": self.critic_scheduler.state_dict(),
            "temperature_scheduler": self.temperature_scheduler.state_dict(),
            "obs_normalizer": self.obs_normalizer.state_dict(),
            "reward_normalizer": self.reward_normalizer.state_dict() if self.reward_normalizer else None,
            "update_count": self.update_count,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.actor.load_state_dict(state_dict["actor"])
        self.critic.load_state_dict(state_dict["critic"])
        self.target_critic.load_state_dict(state_dict["target_critic"])
        self.temperature.load_state_dict(state_dict["temperature"])
        self.actor_optimizer.load_state_dict(state_dict["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state_dict["critic_optimizer"])
        self.temperature_optimizer.load_state_dict(state_dict["temperature_optimizer"])
        self.actor_scheduler.load_state_dict(state_dict["actor_scheduler"])
        self.critic_scheduler.load_state_dict(state_dict["critic_scheduler"])
        self.temperature_scheduler.load_state_dict(state_dict["temperature_scheduler"])
        if state_dict.get("obs_normalizer"):
            self.obs_normalizer.load_state_dict(state_dict["obs_normalizer"])
        if self.reward_normalizer is not None and state_dict.get("reward_normalizer"):
            self.reward_normalizer.load_state_dict(state_dict["reward_normalizer"])
        self.update_count = int(state_dict.get("update_count", 0))
