"""MoE policy with deployment-only YmbotE joint action bounds.

The actor/critic modules keep exactly the same parameter names as the original
EncoderMoEActorCritic.  Consequently an existing PPO/WASABI checkpoint can be
loaded strictly and fine-tuned.  Training and Isaac-Lab inference use the raw
actor output so PPO sees the same action that generated the transition.  The
hard joint clamp is inserted only into exported deployment models; the training
environment applies its own safe target-position clamp and an explicit reward
discourages raw actor outputs outside that range.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from torch.distributions import Normal

from instinct_rl.modules import EncoderMoEActorCritic


class _ClippedActor(nn.Module):
    """Temporary split-ONNX wrapper; it does not change checkpoint parameters."""

    def __init__(self, actor: nn.Module, lower: torch.Tensor, upper: torch.Tensor):
        super().__init__()
        self.actor = actor
        self.register_buffer("lower", lower.detach().clone())
        self.register_buffer("upper", upper.detach().clone())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor(observations), min=self.lower, max=self.upper)


class _ClippedEncoderActor(nn.Module):
    """Temporary combined-ONNX wrapper for encoder plus bounded actor."""

    def __init__(
        self,
        encoders: nn.Module,
        actor: nn.Module,
        lower: torch.Tensor,
        upper: torch.Tensor,
    ):
        super().__init__()
        self.encoders = encoders
        self.actor = actor
        self.register_buffer("lower", lower.detach().clone())
        self.register_buffer("upper", upper.detach().clone())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        encoded_observations = self.encoders(observations)
        return torch.clamp(
            self.actor(encoded_observations),
            min=self.lower,
            max=self.upper,
        )


class YmbotESafeKneeEncoderMoEActorCritic(EncoderMoEActorCritic):
    """Encoder-MoE policy with bounds embedded only in exported deployment graphs."""

    def __init__(
        self,
        *args,
        action_output_clip_min: list[float],
        action_output_clip_max: list[float],
        action_std_clip_max: list[float] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if len(action_output_clip_min) != self.num_actions:
            raise ValueError(
                "action_output_clip_min must contain one value per action: "
                f"expected {self.num_actions}, got {len(action_output_clip_min)}"
            )
        if len(action_output_clip_max) != self.num_actions:
            raise ValueError(
                "action_output_clip_max must contain one value per action: "
                f"expected {self.num_actions}, got {len(action_output_clip_max)}"
            )
        lower = torch.tensor(action_output_clip_min, dtype=self.std.dtype)
        upper = torch.tensor(action_output_clip_max, dtype=self.std.dtype)
        if torch.any(lower >= upper):
            raise ValueError("Each action output lower bound must be smaller than its upper bound")

        # Non-persistent buffers follow the policy device but deliberately stay
        # out of state_dict, preserving strict compatibility with old models.
        self.register_buffer("_action_output_clip_min", lower, persistent=False)
        self.register_buffer("_action_output_clip_max", upper, persistent=False)

        if action_std_clip_max is None:
            std_upper = None
        else:
            if len(action_std_clip_max) != self.num_actions:
                raise ValueError(
                    "action_std_clip_max must contain one value per action: "
                    f"expected {self.num_actions}, got {len(action_std_clip_max)}"
                )
            std_upper = torch.tensor(action_std_clip_max, dtype=self.std.dtype)
            if torch.any(std_upper <= 0.0):
                raise ValueError("Every action standard-deviation upper bound must be positive")
        # This buffer is also non-persistent so checkpoints made before this
        # safety feature continue to load strictly.
        self.register_buffer("_action_std_clip_max", std_upper, persistent=False)
        self.clip_std()

    @torch.no_grad()
    def clip_std(self, min=None, max=None) -> None:
        """Apply PPO's lower bound together with the configured safety cap."""

        if self._action_std_clip_max is not None:
            if max is None:
                max = self._action_std_clip_max
            else:
                max = torch.minimum(
                    torch.as_tensor(max, device=self.std.device, dtype=self.std.dtype),
                    self._action_std_clip_max,
                )

        # ``Tensor.clip`` in the installed PyTorch only accepts both bounds as
        # scalars or both as tensors.  PPO supplies a scalar lower bound while
        # the YmbotE safety envelope is per-joint, so apply the two sides
        # independently and support either representation for each bound.
        clipped_std = self.std
        if min is not None:
            lower = torch.as_tensor(min, device=self.std.device, dtype=self.std.dtype)
            clipped_std = torch.maximum(clipped_std, lower)
        if max is not None:
            upper = torch.as_tensor(max, device=self.std.device, dtype=self.std.dtype)
            clipped_std = torch.minimum(clipped_std, upper)
        self.std.copy_(clipped_std)

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Clamp old checkpoint noise before the first resumed rollout."""

        result = super().load_state_dict(state_dict, *args, **kwargs)
        self.clip_std()
        return result

    @torch.no_grad()
    def prepare_safe_resume(self, optimizer: torch.optim.Optimizer) -> bool:
        """Clear stale Adam momentum for ``std`` after loading a checkpoint.

        PPO restores the optimizer after model parameters.  Without clearing
        these moments, the old optimizer can immediately push the newly
        clamped standard deviations upward again.
        """

        if self._action_std_clip_max is None:
            return False
        self.clip_std()
        std_state = optimizer.state.get(self.std)
        if std_state is not None:
            for value in std_state.values():
                if torch.is_tensor(value):
                    value.zero_()
        return True

    def _clip_actor_output(self, actions: torch.Tensor) -> torch.Tensor:
        return torch.clamp(
            actions,
            min=self._action_output_clip_min,
            max=self._action_output_clip_max,
        )

    def update_distribution(self, observations: torch.Tensor) -> None:
        # Do not hard-clamp the Gaussian mean during PPO.  A clamp with a
        # straight-through gradient makes the forward action constant outside
        # the range while pretending its derivative is one, allowing raw MoE
        # outputs to drift to very large values.  The environment clips q_des
        # and action_bounds_l2 supplies the learnable pressure back into range.
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        encoded_observations = self.encoders(observations)
        return self.actor(encoded_observations)

    def export_as_onnx(
        self,
        observations: torch.Tensor,
        filedir: str,
        encoder_as_seperate_file: bool = True,
    ) -> None:
        """Export the usual split encoder/actor files with bounds inside actor.onnx."""

        self.eval()
        os.makedirs(filedir, exist_ok=True)
        if encoder_as_seperate_file:
            self.encoders.export_as_onnx(observations, filedir, encoder_as_seperate_file)
            with torch.no_grad():
                encoded_observations = self.encoders(observations)
                clipped_actor = _ClippedActor(
                    self.actor,
                    self._action_output_clip_min,
                    self._action_output_clip_max,
                ).eval()
                torch.onnx.export(
                    clipped_actor,
                    encoded_observations,
                    os.path.join(filedir, "actor.onnx"),
                    input_names=["input"],
                    output_names=["output"],
                    opset_version=12,
                )
            print(f"Exported bounded YmbotE actor to {os.path.join(filedir, 'actor.onnx')}")
        else:
            with torch.no_grad():
                clipped_encoder_actor = _ClippedEncoderActor(
                    self.encoders,
                    self.actor,
                    self._action_output_clip_min,
                    self._action_output_clip_max,
                ).eval()
                torch.onnx.export(
                    clipped_encoder_actor,
                    observations,
                    os.path.join(filedir, "encoder_actor_critic.onnx"),
                    input_names=["input"],
                    output_names=["output"],
                    opset_version=17,
                )
            print(
                "Exported bounded YmbotE encoder_actor_critic to "
                f"{os.path.join(filedir, 'encoder_actor_critic.onnx')}"
            )
