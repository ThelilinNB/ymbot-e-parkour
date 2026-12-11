"""Learned Gemini2 no-depth returns and transient camera-only occlusions.

Both transforms operate on raw metric depth images shaped ``[N, H, W, 1]``.
They intentionally preserve the image shape so existing visual policies can be
fine-tuned from checkpoints without changing their observation architecture.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class _DoubleConv(nn.Module):
    """Checkpoint-compatible block used by the depth-noise reproduction."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class _DepthNoiseUNet(nn.Module):
    """Exact inference architecture used by ``depth_noise_reproduction``."""

    def __init__(self, dropout: float = 0.5) -> None:
        super().__init__()
        self.encoder_1 = _DoubleConv(1, 4)
        self.encoder_2 = _DoubleConv(4, 8)
        self.encoder_3 = _DoubleConv(8, 32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = _DoubleConv(32, 64)
        self.dropout = nn.Dropout2d(p=float(dropout))
        self.decoder_3 = _DoubleConv(64 + 32, 32)
        self.decoder_2 = _DoubleConv(32 + 8, 8)
        self.decoder_1 = _DoubleConv(8 + 4, 4)
        self.output = nn.Conv2d(4, 1, kernel_size=1, bias=True)

    @staticmethod
    def _upsample_to(inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return F.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        skip_1 = self.encoder_1(depth)
        skip_2 = self.encoder_2(self.pool(skip_1))
        skip_3 = self.encoder_3(self.pool(skip_2))
        features = self.dropout(self.bottleneck(self.pool(skip_3)))
        features = self.decoder_3(torch.cat((self._upsample_to(features, skip_3), skip_3), dim=1))
        features = self.decoder_2(torch.cat((self._upsample_to(features, skip_2), skip_2), dim=1))
        features = self.decoder_1(torch.cat((self._upsample_to(features, skip_1), skip_1), dim=1))
        return self.output(features)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _curriculum_strength(step: int, warmup_steps: int, ramp_steps: int) -> float:
    """Return a monotonic 0..1 multiplier for sensor-update curricula."""

    if step <= warmup_steps:
        return 0.0
    if ramp_steps <= 0:
        return 1.0
    return min(1.0, max(0.0, (step - warmup_steps) / ramp_steps))


def _as_env_ids(
    env_ids: torch.Tensor | Sequence[int], device: torch.device
) -> torch.Tensor:
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=device, dtype=torch.long)


class NdpDepthDropoutNoiseModel:
    """Apply learned Gemini2 NDP probabilities to clean simulated depth."""

    def __init__(self, cfg, num_envs: int = 1, device: str | torch.device = "cpu") -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.update_step = 0

        checkpoint_path = Path(str(cfg.checkpoint_path)).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"NDP checkpoint does not exist: {checkpoint_path}")
        expected_sha256 = str(getattr(cfg, "checkpoint_sha256", "")).strip().lower()
        if expected_sha256:
            actual_sha256 = _sha256(checkpoint_path)
            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    "NDP checkpoint SHA256 mismatch: "
                    f"expected={expected_sha256}, actual={actual_sha256}, path={checkpoint_path}"
                )

        try:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(checkpoint_path, map_location="cpu")
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ValueError(f"NDP checkpoint has no model_state_dict: {checkpoint_path}")

        model_config = payload.get("model_config", {})
        dropout = float(model_config.get("dropout", 0.5)) if isinstance(model_config, dict) else 0.5
        self.model = _DepthNoiseUNet(dropout=dropout).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.eval().requires_grad_(False)

        self.pos_weight = float(payload.get("pos_weight", 1.0))
        if not math.isfinite(self.pos_weight) or self.pos_weight <= 0.0:
            raise ValueError(f"invalid checkpoint pos_weight: {self.pos_weight!r}")
        calibration = str(cfg.probability_calibration)
        if calibration not in {"raw", "undo_pos_weight"}:
            raise ValueError(f"unsupported NDP probability calibration: {calibration}")
        if str(cfg.sample_mode) not in {"bernoulli", "threshold"}:
            raise ValueError(f"unsupported NDP sample mode: {cfg.sample_mode}")
        if int(cfg.max_batch_size) <= 0:
            raise ValueError("NDP max_batch_size must be positive")
        if int(cfg.inference_interval) <= 0:
            raise ValueError("NDP inference_interval must be positive")
        self.cached_mask = torch.zeros(
            (self.num_envs, int(cfg.input_height), int(cfg.input_width)),
            dtype=torch.bool,
            device=self.device,
        )
        self.mask_age = torch.randint(
            0,
            int(cfg.inference_interval),
            (self.num_envs,),
            dtype=torch.long,
            device=self.device,
        )
        print(
            "[Gemini2 NDP] loaded "
            f"checkpoint={checkpoint_path.name}, calibration={cfg.probability_calibration}, "
            f"refresh_interval={cfg.inference_interval}, device={self.device}"
        )

    def __call__(self, data: torch.Tensor, cfg, env_ids) -> torch.Tensor:
        if data.ndim != 4 or data.shape[-1] != 1:
            raise ValueError(f"NDP input must be [N,H,W,1], got {tuple(data.shape)}")
        if data.shape[1:3] != (int(cfg.input_height), int(cfg.input_width)):
            raise ValueError(
                "NDP input grid mismatch: "
                f"expected {(cfg.input_height, cfg.input_width)}, got {tuple(data.shape[1:3])}"
            )
        ids = _as_env_ids(env_ids, self.device)
        if data.shape[0] != ids.numel():
            raise ValueError(f"NDP batch/env mismatch: {data.shape[0]} != {ids.numel()}")

        self.update_step += 1
        strength = _curriculum_strength(
            self.update_step, int(cfg.warmup_steps), int(cfg.ramp_steps)
        )
        strength *= float(cfg.probability_scale)
        if not bool(cfg.enabled) or strength <= 0.0:
            return data

        interval = int(cfg.inference_interval)
        self.mask_age[ids] += 1
        refresh_local = self.mask_age[ids] >= interval
        refresh_ids = ids[refresh_local]
        refresh_data = data[refresh_local]
        max_batch_size = int(cfg.max_batch_size)
        use_amp = bool(cfg.use_amp) and self.device.type == "cuda"
        for start in range(0, refresh_data.shape[0], max_batch_size):
            end = min(start + max_batch_size, refresh_data.shape[0])
            clean = refresh_data[start:end, :, :, 0]
            network_input = torch.nan_to_num(
                clean, nan=0.0, posinf=float(cfg.max_depth_m), neginf=0.0
            ).clamp(0.0, float(cfg.max_depth_m)).unsqueeze(1).float()
            with torch.inference_mode():
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits = self.model(network_input)
                else:
                    logits = self.model(network_input)
                logits = logits.float()
                if str(cfg.probability_calibration) == "undo_pos_weight":
                    logits = logits - math.log(self.pos_weight)
                probabilities = torch.sigmoid(logits[:, 0])
                probabilities = (probabilities * strength).clamp_(0.0, 1.0)

            valid = (
                torch.isfinite(clean)
                & (clean > float(cfg.min_depth_m))
                & (clean <= float(cfg.max_depth_m))
            )
            if str(cfg.sample_mode) == "bernoulli":
                dropout_mask = torch.rand_like(probabilities) < probabilities
            else:
                dropout_mask = probabilities >= float(cfg.threshold)
            dropout_mask &= valid
            self.cached_mask[refresh_ids[start:end]] = dropout_mask
        self.mask_age[refresh_ids] = 0

        clean_all = data[:, :, :, 0]
        currently_valid = (
            torch.isfinite(clean_all)
            & (clean_all > float(cfg.min_depth_m))
            & (clean_all <= float(cfg.max_depth_m))
        )
        dropout_mask = self.cached_mask[ids] & currently_valid
        result = data.clone()
        result[:, :, :, 0].masked_fill_(dropout_mask, float(cfg.no_depth_value))
        return result

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # The curriculum is deliberately global and must not restart whenever
        # one vectorized environment resets.  Only its persistent dropout mask
        # is cleared and assigned a staggered refresh phase.
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = _as_env_ids(env_ids, self.device)
        self.cached_mask[ids] = False
        self.mask_age[ids] = torch.randint(
            0,
            int(self.cfg.inference_interval),
            (ids.numel(),),
            dtype=torch.long,
            device=self.device,
        )


class TransientOcclusionNoiseModel:
    """Generate moving, irregular, camera-only no-return regions.

    This is a perception augmentation, not a physical collision object.  Each
    environment independently starts an occlusion, moves it for a bounded
    number of camera updates, removes it, and observes a cooldown.
    """

    def __init__(self, cfg, num_envs: int = 1, device: str | torch.device = "cpu") -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.update_step = 0
        self.remaining = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.cooldown = torch.zeros_like(self.remaining)
        self.center_x = torch.zeros(self.num_envs, device=self.device)
        self.center_y = torch.zeros(self.num_envs, device=self.device)
        self.radius_x = torch.zeros(self.num_envs, device=self.device)
        self.radius_y = torch.zeros(self.num_envs, device=self.device)
        self.velocity_x = torch.zeros(self.num_envs, device=self.device)
        self.velocity_y = torch.zeros(self.num_envs, device=self.device)
        self.skew = torch.zeros(self.num_envs, device=self.device)
        self.irregularity = torch.zeros(self.num_envs, device=self.device)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self._grid_shape: tuple[int, int] | None = None
        self._grid_x: torch.Tensor | None = None
        self._grid_y: torch.Tensor | None = None
        self._validate_cfg(cfg)
        print(
            "[Transient visual occlusion] "
            f"start_probability={cfg.start_probability}, duration={cfg.duration_frames_range}, "
            "collision_geometry=False"
        )

    @staticmethod
    def _validate_range(name: str, value, *, minimum: float | None = None) -> None:
        if len(value) != 2 or value[0] > value[1]:
            raise ValueError(f"invalid {name}: {value}")
        if minimum is not None and value[0] < minimum:
            raise ValueError(f"{name} must start at or above {minimum}: {value}")

    def _validate_cfg(self, cfg) -> None:
        if not 0.0 <= float(cfg.start_probability) <= 1.0:
            raise ValueError("occlusion start_probability must be in [0,1]")
        self._validate_range("duration_frames_range", cfg.duration_frames_range, minimum=1)
        self._validate_range("cooldown_frames_range", cfg.cooldown_frames_range, minimum=0)
        self._validate_range("center_x_range", cfg.center_x_range)
        self._validate_range("center_y_range", cfg.center_y_range)
        self._validate_range("radius_x_range", cfg.radius_x_range, minimum=1.0e-6)
        self._validate_range("radius_y_range", cfg.radius_y_range, minimum=1.0e-6)
        self._validate_range("velocity_x_range", cfg.velocity_x_range)
        self._validate_range("velocity_y_range", cfg.velocity_y_range)
        self._validate_range("skew_range", cfg.skew_range)
        self._validate_range("irregularity_range", cfg.irregularity_range, minimum=0.0)

    def _uniform(self, value_range, count: int) -> torch.Tensor:
        low, high = float(value_range[0]), float(value_range[1])
        return torch.empty(count, device=self.device).uniform_(low, high)

    def _integers(self, value_range, count: int) -> torch.Tensor:
        low, high = int(value_range[0]), int(value_range[1])
        return torch.randint(low, high + 1, (count,), device=self.device)

    def _sample_new_occlusions(self, global_ids: torch.Tensor, cfg) -> None:
        count = int(global_ids.numel())
        if count == 0:
            return
        self.remaining[global_ids] = self._integers(cfg.duration_frames_range, count)
        self.center_x[global_ids] = self._uniform(cfg.center_x_range, count)
        self.center_y[global_ids] = self._uniform(cfg.center_y_range, count)
        self.radius_x[global_ids] = self._uniform(cfg.radius_x_range, count)
        self.radius_y[global_ids] = self._uniform(cfg.radius_y_range, count)
        self.velocity_x[global_ids] = self._uniform(cfg.velocity_x_range, count)
        self.velocity_y[global_ids] = self._uniform(cfg.velocity_y_range, count)
        self.skew[global_ids] = self._uniform(cfg.skew_range, count)
        self.irregularity[global_ids] = self._uniform(cfg.irregularity_range, count)
        self.phase[global_ids] = self._uniform((0.0, 2.0 * math.pi), count)

    def _ensure_grid(self, height: int, width: int, dtype: torch.dtype) -> None:
        if self._grid_shape == (height, width) and self._grid_x is not None:
            if self._grid_x.dtype == dtype:
                return
        self._grid_shape = (height, width)
        self._grid_x = torch.linspace(0.0, 1.0, width, device=self.device, dtype=dtype).view(1, 1, width)
        self._grid_y = torch.linspace(0.0, 1.0, height, device=self.device, dtype=dtype).view(1, height, 1)

    def __call__(self, data: torch.Tensor, cfg, env_ids) -> torch.Tensor:
        if data.ndim != 4 or data.shape[-1] != 1:
            raise ValueError(f"occlusion input must be [N,H,W,1], got {tuple(data.shape)}")
        ids = _as_env_ids(env_ids, self.device)
        if data.shape[0] != ids.numel():
            raise ValueError(f"occlusion batch/env mismatch: {data.shape[0]} != {ids.numel()}")
        self.update_step += 1
        if not bool(cfg.enabled):
            return data

        strength = _curriculum_strength(
            self.update_step, int(cfg.warmup_steps), int(cfg.ramp_steps)
        )
        inactive = self.remaining[ids] <= 0
        self.cooldown[ids] = torch.clamp(self.cooldown[ids] - inactive.long(), min=0)
        eligible = inactive & (self.cooldown[ids] == 0)
        start_probability = float(cfg.start_probability) * strength
        starts = eligible & (torch.rand(ids.numel(), device=self.device) < start_probability)
        self._sample_new_occlusions(ids[starts], cfg)

        active = self.remaining[ids] > 0
        if not torch.any(active):
            return data

        active_local = torch.nonzero(active, as_tuple=False).flatten()
        active_global = ids[active_local]
        new_x = self.center_x[active_global] + self.velocity_x[active_global]
        new_y = self.center_y[active_global] + self.velocity_y[active_global]
        bounce_x = (new_x < 0.0) | (new_x > 1.0)
        bounce_y = (new_y < 0.0) | (new_y > 1.0)
        self.velocity_x[active_global[bounce_x]] *= -1.0
        self.velocity_y[active_global[bounce_y]] *= -1.0
        self.center_x[active_global] = new_x.clamp_(0.0, 1.0)
        self.center_y[active_global] = new_y.clamp_(0.0, 1.0)

        self._ensure_grid(data.shape[1], data.shape[2], data.dtype)
        assert self._grid_x is not None and self._grid_y is not None
        dx = (
            self._grid_x - self.center_x[active_global, None, None]
        ) / self.radius_x[active_global, None, None]
        dy = (
            self._grid_y - self.center_y[active_global, None, None]
        ) / self.radius_y[active_global, None, None]
        edge_weight = (1.0 - dy.abs()).clamp_(0.0, 1.0)
        warped_x = (
            dx
            + self.skew[active_global, None, None] * dy
            + self.irregularity[active_global, None, None]
            * torch.sin(3.0 * math.pi * dy + self.phase[active_global, None, None])
            * edge_weight
        )
        mask = warped_x.square() + dy.square() <= 1.0
        result = data.clone()
        active_images = result[active_local, :, :, 0]
        active_images.masked_fill_(mask, float(cfg.no_depth_value))
        result[active_local, :, :, 0] = active_images

        self.remaining[active_global] -= 1
        finished = self.remaining[active_global] <= 0
        finished_global = active_global[finished]
        if finished_global.numel() > 0:
            self.cooldown[finished_global] = self._integers(
                cfg.cooldown_frames_range, int(finished_global.numel())
            )
        return result

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = _as_env_ids(env_ids, self.device)
        self.remaining[ids] = 0
        self.cooldown[ids] = 0


__all__ = [
    "NdpDepthDropoutNoiseModel",
    "TransientOcclusionNoiseModel",
    "_DepthNoiseUNet",
    "_curriculum_strength",
]
