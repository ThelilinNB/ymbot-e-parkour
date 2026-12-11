# SPDX-License-Identifier: Apache-2.0

"""FlashSAC actor and distributional critic adapted from UniLab (Apache-2.0).

Modified for InstinctLab's synchronous Isaac Lab training path.
"""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
from instinct_rl.modules.parallel_layer import ParallelLayer

from .layers import (
    EnsembleCategoricalValue,
    EnsembleFlashSACBlock,
    EnsembleFlashSACEmbedder,
    EnsembleUnitRMSNorm,
    FlashSACBlock,
    FlashSACEmbedder,
    NormalTanhPolicy,
    UnitRMSNorm,
)


def _flat_segment_size(segments: dict[str, tuple[int, ...]]) -> int:
    return sum(math.prod(shape) for shape in segments.values())


def _build_observation_encoder(
    observation_segments: dict[str, tuple[int, ...]] | None,
    encoder_configs: dict[str, dict] | None,
    device: str | torch.device,
) -> ParallelLayer | None:
    if not encoder_configs:
        return None
    if observation_segments is None:
        raise ValueError("FlashSAC observation encoder requires named observation segments")
    return ParallelLayer(
        input_segments=observation_segments,
        block_configs=encoder_configs,
    ).to(device)


def _normalize_module_tree(module: nn.Module) -> None:
    with torch.no_grad():
        for child in module.modules():
            if child is module:
                continue
            normalize = getattr(child, "normalize_parameters", None)
            if callable(normalize):
                normalize()


class FlashSACActor(nn.Module):
    """Block actor with temporally correlated zeta-distributed exploration noise."""

    zeta_cdf: torch.Tensor
    _noise: torch.Tensor
    _repeat_count: torch.Tensor
    _repeat_target: torch.Tensor

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
        noise_zeta_mu: float = 2.0,
        noise_zeta_max: int = 16,
        device: str | torch.device = "cpu",
        observation_segments: dict[str, tuple[int, ...]] | None = None,
        encoder_configs: dict[str, dict] | None = None,
    ):
        super().__init__()
        self.observation_encoder = _build_observation_encoder(
            observation_segments,
            encoder_configs,
            device,
        )
        encoded_input_dim = (
            self.observation_encoder.numel_output
            if self.observation_encoder is not None
            else input_dim
        )
        self.embedder = FlashSACEmbedder(input_dim=encoded_input_dim, hidden_dim=hidden_dim)
        self.encoder = nn.ModuleList([FlashSACBlock(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.predictor = NormalTanhPolicy(hidden_dim=hidden_dim, action_dim=action_dim)
        ns = torch.arange(1, noise_zeta_max + 1, dtype=torch.float32)
        pmf = ns.pow(-noise_zeta_mu)
        self.register_buffer("zeta_cdf", torch.cumsum(pmf / pmf.sum(), dim=0))
        self.register_buffer("_noise", torch.zeros(0), persistent=False)
        self.register_buffer("_repeat_count", torch.zeros(0, dtype=torch.int32), persistent=False)
        self.register_buffer("_repeat_target", torch.zeros(0, dtype=torch.int32), persistent=False)
        self.to(device)
        self.normalize_parameters()

    def normalize_parameters(self) -> None:
        _normalize_module_tree(self)

    def _encode(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        if self.observation_encoder is not None:
            observations = self.observation_encoder(observations)
        x = self.embedder(observations, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return cast(torch.Tensor, self.post_norm(x))

    def get_mean_and_std(self, observations: torch.Tensor, training: bool) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predictor.get_mean_and_std(self._encode(observations, training=training))

    def forward(self, observations: torch.Tensor, training: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(self._encode(observations, training)))

    def _ensure_exploration_state(
        self, batch_size: int, action_dim: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        if (
            self._noise.numel() == batch_size * action_dim
            and self._noise.device == device
            and self._noise.dtype == dtype
        ):
            return
        self._noise = torch.zeros(batch_size, action_dim, device=device, dtype=dtype)
        self._repeat_count = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self._repeat_target = torch.zeros(batch_size, device=device, dtype=torch.int32)

    def _sample_repeat_targets(self, batch_size: int, device: torch.device) -> torch.Tensor:
        draws = torch.rand(batch_size, device=device)
        return cast(torch.Tensor, torch.searchsorted(self.zeta_cdf.to(device), draws).to(torch.int32) + 1)

    @torch.no_grad()
    def explore(
        self,
        obs: torch.Tensor,
        dones: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        mean, std = self.get_mean_and_std(obs, training=False)
        if deterministic:
            return torch.tanh(mean)

        batch_size, action_dim = mean.shape
        self._ensure_exploration_state(batch_size, action_dim, mean.device, mean.dtype)
        done_mask = (
            torch.zeros(batch_size, device=mean.device, dtype=torch.bool)
            if dones is None
            else dones.to(device=mean.device).reshape(-1) > 0.5
        )
        reinitialize = done_mask | (self._repeat_count <= 0) | (self._repeat_count >= self._repeat_target)
        if torch.any(reinitialize):
            new_noise = torch.randn_like(mean)
            new_target = self._sample_repeat_targets(batch_size, mean.device)
            self._noise = torch.where(reinitialize.unsqueeze(-1), new_noise, self._noise)
            self._repeat_target = torch.where(reinitialize, new_target, self._repeat_target)
            self._repeat_count = torch.where(
                reinitialize, torch.zeros_like(self._repeat_count), self._repeat_count
            )
        action = torch.tanh(mean + std * self._noise)
        self._repeat_count.add_(1)
        return action

    @torch.no_grad()
    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.explore(obs, deterministic=True)


class FlashSACDoubleCritic(nn.Module):
    """Two categorical Q-functions evaluated in one ensemble network."""

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        num_qs: int = 2,
        device: str | torch.device = "cpu",
        observation_segments: dict[str, tuple[int, ...]] | None = None,
        encoder_configs: dict[str, dict] | None = None,
    ):
        super().__init__()
        self.observation_encoder = _build_observation_encoder(
            observation_segments,
            encoder_configs,
            device,
        )
        if self.observation_encoder is None:
            encoded_input_dim = input_dim
        else:
            raw_observation_dim = _flat_segment_size(observation_segments)
            non_observation_dim = input_dim - raw_observation_dim
            if non_observation_dim < 0:
                raise ValueError(
                    "FlashSAC critic input is smaller than its observation format: "
                    f"{input_dim} < {raw_observation_dim}"
                )
            encoded_input_dim = self.observation_encoder.numel_output + non_observation_dim
        self.embedder = EnsembleFlashSACEmbedder(num_qs, encoded_input_dim, hidden_dim)
        self.encoder = nn.ModuleList(
            [EnsembleFlashSACBlock(num_qs, hidden_dim) for _ in range(num_blocks)]
        )
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
        self.predictor = EnsembleCategoricalValue(num_qs, hidden_dim, num_bins, min_v, max_v)
        self.to(device)
        self.normalize_parameters()

    def normalize_parameters(self) -> None:
        _normalize_module_tree(self)

    def forward(
        self, observations: torch.Tensor, actions: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.observation_encoder is not None:
            observations = self.observation_encoder(observations)
        x = torch.cat((observations, actions), dim=-1)
        x = x.unsqueeze(0).expand(self.predictor.logit_w.weight.shape[0], -1, -1)
        x = self.embedder(x, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(self.post_norm(x)))


class FlashSACTemperature(nn.Module):
    def __init__(self, initial_value: float = 0.01):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([math.log(initial_value)], dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_temp)
