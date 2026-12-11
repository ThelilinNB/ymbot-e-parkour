# SPDX-License-Identifier: Apache-2.0

"""Portable inference/export helpers for FlashSAC policies."""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from .learner import EmpiricalNormalization, FlashSACLearner


class FlashSACInferenceModule(nn.Module):
    """Deterministic FlashSAC actor with normalization and optional action bounds."""

    def __init__(
        self,
        learner: FlashSACLearner,
        action_output_clip_min: torch.Tensor | None = None,
        action_output_clip_max: torch.Tensor | None = None,
    ):
        super().__init__()
        self.actor = learner.actor
        self.obs_normalizer = learner.obs_normalizer
        self.normalize_observations = isinstance(self.obs_normalizer, EmpiricalNormalization)
        if (action_output_clip_min is None) != (action_output_clip_max is None):
            raise ValueError("FlashSAC action output bounds must provide both lower and upper tensors")
        if action_output_clip_min is not None:
            if action_output_clip_min.shape != (learner.action_dim,):
                raise ValueError(
                    "FlashSAC action output bounds must contain one value per action: "
                    f"expected {learner.action_dim}, got {tuple(action_output_clip_min.shape)}"
                )
            if torch.any(action_output_clip_min >= action_output_clip_max):
                raise ValueError("Each FlashSAC action output lower bound must be below its upper bound")
            self.register_buffer("action_output_clip_min", action_output_clip_min.detach().clone())
            self.register_buffer("action_output_clip_max", action_output_clip_max.detach().clone())
        else:
            self.action_output_clip_min = None
            self.action_output_clip_max = None

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if self.normalize_observations:
            observations = self.obs_normalizer(observations, update=False)
        mean, _ = self.actor.get_mean_and_std(observations, training=False)
        actions = torch.tanh(mean)
        if self.action_output_clip_min is not None:
            actions = torch.clamp(
                actions,
                min=self.action_output_clip_min,
                max=self.action_output_clip_max,
            )
        return actions


def export_flash_sac_policy(
    learner: FlashSACLearner,
    observations: torch.Tensor,
    path: str,
    action_output_clip_min: torch.Tensor | None = None,
    action_output_clip_max: torch.Tensor | None = None,
) -> None:
    """Export the deterministic actor as one dynamic-batch ONNX graph."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    module = FlashSACInferenceModule(
        learner,
        action_output_clip_min,
        action_output_clip_max,
    ).eval()
    observations = observations.detach().to(learner.device, dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            module,
            observations,
            path,
            input_names=["observations"],
            output_names=["actions"],
            dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch"}},
            opset_version=17,
        )


class FlashSACOnnxPolicy:
    """ONNXRuntime wrapper for the single-file FlashSAC actor graph."""

    def __init__(self, path: str):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ImportError(
                "--useonnx for FlashSAC requires onnxruntime. Install it in the Isaac Sim environment."
            ) from error
        if not os.path.isfile(path):
            raise FileNotFoundError(f"FlashSAC ONNX actor not found: {path}")
        self._session = ort.InferenceSession(path, providers=ort.get_available_providers())
        self._input_name = self._session.get_inputs()[0].name

    def __call__(self, observations: torch.Tensor) -> torch.Tensor:
        actions = self._session.run(
            None, {self._input_name: observations.detach().float().cpu().numpy()}
        )[0]
        return torch.from_numpy(actions).to(device=observations.device, dtype=observations.dtype)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        """Keep a common policy interface; FlashSAC inference is stateless."""
