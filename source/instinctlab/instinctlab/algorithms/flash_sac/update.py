# SPDX-License-Identifier: Apache-2.0

"""Small FlashSAC update helpers adapted from UniLab (Apache-2.0)."""

from __future__ import annotations

import math

import torch


def build_lr_lambda(init_lr: float, peak_lr: float, end_lr: float, warmup_steps: int, decay_steps: int):
    init_ratio = init_lr / peak_lr if peak_lr > 0 else 1.0
    end_ratio = end_lr / peak_lr if peak_lr > 0 else 1.0
    warmup_steps = max(int(warmup_steps), 0)
    decay_steps = max(int(decay_steps), warmup_steps + 1)

    def schedule(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            progress = float(step) / float(max(warmup_steps, 1))
            return init_ratio + (1.0 - init_ratio) * progress
        progress = min(max((step - warmup_steps) / float(decay_steps - warmup_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_ratio + (1.0 - end_ratio) * cosine

    return schedule


def select_min_q_log_probs(next_q_values: torch.Tensor, next_q_log_probs: torch.Tensor) -> torch.Tensor:
    num_bins = next_q_log_probs.shape[-1]
    min_indices = next_q_values.argmin(dim=0)
    gather_index = min_indices[None, :, None].expand(1, -1, num_bins)
    return torch.gather(next_q_log_probs, dim=0, index=gather_index)[0]


def resolve_target_entropy(action_dim: int, target_sigma: float, target_entropy: float | None) -> float:
    if target_entropy is not None:
        return float(target_entropy)
    sigma = max(float(target_sigma), 1e-6)
    per_dim_entropy = 0.5 * math.log(2.0 * math.pi * math.e * sigma * sigma)
    return float(action_dim) * per_dim_entropy
