"""PIE policy and PPO extensions for Ymbot E parkour."""

# 中文导读：本文件定义 Ymbot E parkour 使用的 PIE 策略网络和 PPO 扩展，重点处理深度特征、历史观测和动作分布。

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

import instinct_rl.algorithms as algorithms
from instinct_rl.algorithms.ppo import PPO
from instinct_rl.utils.utils import get_obs_slice, get_subobs_size


def _activation(name: str) -> nn.Module:
    """内部辅助函数 `_activation`，用于拆分 parkour 主流程中的局部计算步骤。"""
    # 把配置里的字符串激活函数名映射成 PyTorch module，便于在 cfg 中自由切换网络非线性。
    activations = {
        "elu": nn.ELU,
        "relu": nn.ReLU,
        "lrelu": nn.LeakyReLU,
        "selu": nn.SELU,
        "silu": nn.SiLU,
        "tanh": nn.Tanh,
    }
    try:
        return activations[name.lower()]()
    except KeyError as exc:
        raise ValueError(f"Unsupported activation: {name}") from exc


def _mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    activation: str,
    output_activation: bool = False,
) -> nn.Sequential:
    """内部辅助函数 `_mlp`，用于拆分 parkour 主流程中的局部计算步骤。"""
    # 根据输入维、隐藏层维度、输出维度拼出完整 MLP 维度序列。
    dims = [input_dim, *hidden_dims, output_dim]
    layers: list[nn.Module] = []
    for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        # 每一层都是 Linear，除最后一层外默认接激活函数。
        layers.append(nn.Linear(in_dim, out_dim))
        if index < len(dims) - 2 or output_activation:
            layers.append(_activation(activation))
    return nn.Sequential(*layers)


class DepthSpatialEncoder(nn.Module):
    """Encode a depth stack while preserving spatial tokens."""
    # 中文说明：DepthSpatialEncoder 类，封装 parkour 任务中的一组相关状态和操作。

    def __init__(
        self,
        stack_frames: int,
        height: int,
        width: int,
        channels: Sequence[int],
        token_dim: int,
    ):
        """内部辅助函数 `__init__`，用于拆分 parkour 主流程中的局部计算步骤。"""
        super().__init__()
        if len(channels) != 2:
            raise ValueError("PIE depth encoder expects exactly two convolution channel sizes.")

        # depth_stack 形状通常是 [batch, stack_frames, H, W]，
        # 两层卷积把深度图压成较小的空间特征图，同时保留空间 token 结构。
        self.encoder = nn.Sequential(
            nn.Conv2d(stack_frames, channels[0], kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(channels[0], channels[1], kernel_size=3, stride=2),
            nn.ReLU(),
        )
        # 如果卷积输出通道和 token_dim 不同，用 1x1 卷积投影到 attention 需要的 token 维度。
        self.token_projection = (
            nn.Identity() if channels[-1] == token_dim else nn.Conv2d(channels[-1], token_dim, kernel_size=1)
        )

        # 手动计算卷积后的 H/W，用来提前知道 token 数量，也能尽早发现输入图太小。
        spatial_height = self._conv_output(self._conv_output(height, 5, 2), 3, 2)
        spatial_width = self._conv_output(self._conv_output(width, 5, 2), 3, 2)
        if spatial_height <= 0 or spatial_width <= 0:
            raise ValueError(f"Depth image ({height}, {width}) is too small for the PIE CNN.")
        # Keep the exact image-to-token geometry so debug tools can map cross-attention
        # back to the input without treating the tokens as uniformly tiled pixels.
        receptive_field = 1
        token_stride = 1
        for kernel_size, stride in ((5, 2), (3, 2)):
            receptive_field += (kernel_size - 1) * token_stride
            token_stride *= stride
        self.input_shape = (height, width)
        self.spatial_shape = (spatial_height, spatial_width)
        self.token_receptive_field = (receptive_field, receptive_field)
        self.token_stride = (token_stride, token_stride)
        self.num_tokens = spatial_height * spatial_width

    @staticmethod
    def _conv_output(size: int, kernel: int, stride: int) -> int:
        """内部辅助函数 `_conv_output`，用于拆分 parkour 主流程中的局部计算步骤。"""
        return (size - kernel) // stride + 1

    def forward(self, depth_stack: torch.Tensor) -> torch.Tensor:
        """神经网络前向传播入口，把输入张量变换成当前模块的输出。"""
        # 输出 features: [B, token_dim, H', W']。
        features = self.token_projection(self.encoder(depth_stack))
        # 展平成 token 序列：[B, H'*W', token_dim]，供 MultiheadAttention 使用。
        return features.flatten(2).transpose(1, 2)


class DepthCrossAttention(nn.Module):
    """Use current proprioception as a query over depth spatial tokens."""
    # 中文说明：DepthCrossAttention 类，封装 parkour 任务中的一组相关状态和操作。

    def __init__(
        self,
        proprio_dim: int,
        token_dim: int,
        model_dim: int,
        num_heads: int,
        output_dim: int,
        dropout: float,
        activation: str,
    ):
        """内部辅助函数 `__init__`，用于拆分 parkour 主流程中的局部计算步骤。"""
        super().__init__()
        # 当前本体感知向量先投影成 query，表示“机器人当前状态想从深度图里查询什么信息”。
        self.query_projection = nn.Linear(proprio_dim, model_dim)
        # key/value 来自深度空间 token；batch_first=True 使张量维度为 [B, T, C]。
        self.attention = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            kdim=token_dim,
            vdim=token_dim,
            dropout=dropout,
            batch_first=True,
        )
        # attention 输出再压成固定长度 depth latent，供 actor 使用。
        self.output_projection = _mlp(model_dim, [], output_dim, activation, output_activation=True)
        # 推理/训练默认不请求权重，保持原有的快速 attention 路径。play.py 可以显式打开
        # 该开关，以读取这一次真实前向计算产生的每个 head 的空间注意力。
        self.capture_attention_weights = False
        self.last_attention_weights: torch.Tensor | None = None

    def set_attention_capture(self, enabled: bool) -> None:
        """Enable or disable caching the attention weights from the next forward passes."""
        self.capture_attention_weights = enabled
        self.last_attention_weights = None

    def forward(self, proprioception: torch.Tensor, depth_tokens: torch.Tensor) -> torch.Tensor:
        """神经网络前向传播入口，把输入张量变换成当前模块的输出。"""
        # query 只有一个 token：[B, 1, model_dim]。
        query = self.query_projection(proprioception).unsqueeze(1)
        # 用本体感知 query 去 attend 整张深度图 token，得到状态相关的地形特征。
        attended, attention_weights = self.attention(
            query,
            depth_tokens,
            depth_tokens,
            need_weights=self.capture_attention_weights,
            average_attn_weights=False,
        )
        if self.capture_attention_weights:
            # [B, heads, 1, spatial_tokens]。detach 避免 debug cache 持有训练图。
            self.last_attention_weights = attention_weights.detach()
        return self.output_projection(attended.squeeze(1))


class PieActorCritic(nn.Module):
    """Depth-based PIE actor-critic compatible with Instinct-RL."""
    # 中文说明：PIE actor-critic 策略网络，把深度图、本体感知和历史信息融合后输出动作/价值。

    is_recurrent = False

    def __init__(
        self,
        obs_format,
        num_actions: int,
        num_rewards: int = 1,
        init_noise_std: float = 1.0,
        actor_hidden_dims: Sequence[int] = (512, 256, 128),
        critic_hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        depth_component: str = "depth_image",
        current_components: Sequence[str] = (
            "base_ang_vel",
            "projected_gravity",
            "velocity_commands",
            "joint_pos",
            "joint_vel",
            "actions",
        ),
        current_component_dims: Mapping[str, int] | None = None,
        history_components: Sequence[str] | None = None,
        history_encoder_dims: Sequence[int] = (256, 128),
        history_latent_dim: int = 64,
        depth_encoder_channels: Sequence[int] = (32, 64),
        depth_token_dim: int = 64,
        cross_attention_dim: int = 64,
        cross_attention_heads: int = 8,
        depth_latent_dim: int = 128,
        cross_attention_dropout: float = 0.0,
        use_velocity_estimation: bool = True,
        velocity_dim: int = 3,
        use_terrain_reconstruction: bool = True,
        terrain_scan_dim: int = 187,
        terrain_decoder_dims: Sequence[int] = (256, 128),
        terrain_front_only: bool = True,
        terrain_grid_cols: int = 17,
        terrain_grid_rows: int = 11,
        terrain_x_min: float = 0.0,
        terrain_resolution: float = 0.1,
        **kwargs,
    ):
        """内部辅助函数 `__init__`，用于拆分 parkour 主流程中的局部计算步骤。"""
        super().__init__()
        if kwargs:
            print(f"[PieActorCritic] Ignoring extra arguments: {sorted(kwargs)}")

        # obs_format 记录每个观测项在扁平 obs 向量中的形状和顺序。
        self._obs_segments = obs_format["policy"]
        self._critic_obs_segments = obs_format.get("critic", self._obs_segments)
        self.depth_component = depth_component
        self.current_components = tuple(current_components)
        self.history_components = tuple(history_components or current_components)
        self.current_component_dims = dict(current_component_dims or {})
        self.use_velocity_estimation = use_velocity_estimation
        self.use_terrain_reconstruction = use_terrain_reconstruction

        # 所有 actor 需要的观测项都必须存在，否则后续切片会读错。
        for component in (*self.current_components, *self.history_components, depth_component):
            if component not in self._obs_segments:
                raise KeyError(f"PIE policy observation is missing component '{component}'.")

        # depth observation 必须是 [stack_frames, height, width]。
        depth_shape = tuple(self._obs_segments[depth_component])
        if len(depth_shape) != 3:
            raise ValueError(f"Expected depth observation shape (frames, height, width), got {depth_shape}.")
        depth_frames, depth_height, depth_width = depth_shape

        # proprio_dim 只取每个历史观测项的“当前帧”部分，而不是整段历史。
        proprio_dim = 0
        for component in self.current_components:
            component_size = math.prod(self._obs_segments[component])
            current_dim = self.current_component_dims.get(component)
            if current_dim is None:
                raise KeyError(f"Missing current_component_dims entry for '{component}'.")
            if component_size % current_dim != 0:
                raise ValueError(
                    f"Observation '{component}' size {component_size} is not divisible by current size {current_dim}."
                )
            proprio_dim += current_dim

        # history_encoder 读取完整历史窗口，用 MLP 压成 history latent。
        history_input_dim = sum(math.prod(self._obs_segments[name]) for name in self.history_components)
        self.history_encoder = _mlp(
            history_input_dim,
            history_encoder_dims,
            history_latent_dim,
            activation,
        )
        # 深度图先过 CNN 得到空间 token。
        self.depth_encoder = DepthSpatialEncoder(
            stack_frames=depth_frames,
            height=depth_height,
            width=depth_width,
            channels=depth_encoder_channels,
            token_dim=depth_token_dim,
        )
        # 当前本体感知作为 query，按当前状态从深度 token 中提取地形 latent。
        self.depth_cross_attention = DepthCrossAttention(
            proprio_dim=proprio_dim,
            token_dim=depth_token_dim,
            model_dim=cross_attention_dim,
            num_heads=cross_attention_heads,
            output_dim=depth_latent_dim,
            dropout=cross_attention_dropout,
            activation=activation,
        )

        # actor 输入 = 当前本体感知 + 历史 latent + 深度 latent。
        actor_input_dim = proprio_dim + history_latent_dim + depth_latent_dim
        self.actor = _mlp(actor_input_dim, actor_hidden_dims, num_actions, activation)

        # critic 使用完整 critic obs，再拼上同一个 history latent，帮助价值函数理解时序状态。
        critic_input_dim = get_subobs_size(self._critic_obs_segments) + history_latent_dim
        self.critic = _mlp(critic_input_dim, critic_hidden_dims, num_rewards, activation)

        # 辅助头：用 history latent 估计 base velocity，给历史编码器额外监督。
        self.velocity_estimator = (
            _mlp(history_latent_dim, (32,), velocity_dim, activation) if use_velocity_estimation else None
        )

        # terrain reconstruction 辅助头默认只重建机器人前方的 height scan 区域。
        terrain_output_dim = terrain_scan_dim
        if terrain_front_only:
            size_x = (terrain_grid_cols - 1) * terrain_resolution
            # terrain_x_min 决定从哪一列开始算“前方区域”。
            x_min_index = max(0, int((terrain_x_min + size_x / 2) / terrain_resolution))
            front_indices = [
                row * terrain_grid_cols + col
                for row in range(terrain_grid_rows)
                for col in range(x_min_index, terrain_grid_cols)
            ]
            self.register_buffer("terrain_front_indices", torch.tensor(front_indices, dtype=torch.long))
            terrain_output_dim = len(front_indices)
        else:
            self.terrain_front_indices = None

        # terrain_decoder 用 actor feature 重建地形高度，促使深度 latent 学到有用几何信息。
        self.terrain_decoder = (
            _mlp(actor_input_dim, terrain_decoder_dims, terrain_output_dim, activation)
            if use_terrain_reconstruction
            else None
        )
        self.terrain_output_dim = terrain_output_dim

        # PPO 连续动作策略的可学习标准差；mean 由 actor 输出。
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution: Normal | None = None
        # 保存最近一次 actor 前向的辅助预测，供 PPO compute_losses 读取。
        self._last_velocity_prediction: torch.Tensor | None = None
        self._last_actor_features: torch.Tensor | None = None
        Normal.set_default_validate_args = False

        print(
            "[PieActorCritic] "
            f"actor={actor_input_dim} (proprio={proprio_dim}, history={history_latent_dim}, depth={depth_latent_dim}), "
            f"depth={depth_shape}, tokens={self.depth_encoder.num_tokens}, terrain={terrain_output_dim}"
        )

    def _component(self, observations: torch.Tensor, component: str, critic: bool = False) -> torch.Tensor:
        """内部辅助函数 `_component`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # 根据 obs_segments 找到 component 在扁平观测向量中的 slice，并恢复为扁平 feature。
        segments = self._critic_obs_segments if critic else self._obs_segments
        component_slice, component_shape = get_obs_slice(segments, component)
        return observations[..., component_slice].reshape(*observations.shape[:-1], math.prod(component_shape))

    def _current_proprioception(self, observations: torch.Tensor) -> torch.Tensor:
        """内部辅助函数 `_current_proprioception`，用于拆分 parkour 主流程中的局部计算步骤。"""
        components = []
        for name in self.current_components:
            current_dim = self.current_component_dims[name]
            # 每个 component 可能含历史维度；这里只取最后 current_dim，代表当前时刻。
            components.append(self._component(observations, name)[..., -current_dim:])
        return torch.cat(components, dim=-1)

    def _history(self, observations: torch.Tensor, critic: bool = False) -> torch.Tensor:
        """内部辅助函数 `_history`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # 把配置指定的历史观测项直接拼接，交给 history_encoder 压缩。
        return torch.cat([self._component(observations, name, critic=critic) for name in self.history_components], dim=-1)

    def _depth(self, observations: torch.Tensor) -> torch.Tensor:
        """内部辅助函数 `_depth`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # 深度图需要恢复成 [B, frames, H, W]，不能像普通观测一样只当扁平向量。
        depth_slice, depth_shape = get_obs_slice(self._obs_segments, self.depth_component)
        return observations[..., depth_slice].reshape(*observations.shape[:-1], *depth_shape)

    def _actor_features(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """内部辅助函数 `_actor_features`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # 当前本体状态：给 actor 直接使用，也给 cross-attention 当 query。
        proprioception = self._current_proprioception(observations)
        # 历史特征：来自过去若干帧的本体/动作等信息。
        history_feature = self.history_encoder(self._history(observations))
        # 深度特征：先 CNN token，再按当前状态注意力聚合。
        depth_tokens = self.depth_encoder(self._depth(observations))
        depth_feature = self.depth_cross_attention(proprioception, depth_tokens)
        # actor feature 是三类信息的拼接；history_feature 单独返回给速度辅助头。
        return torch.cat((proprioception, history_feature, depth_feature), dim=-1), history_feature

    def update_distribution(self, observations: torch.Tensor) -> None:
        """根据当前观测重新计算 actor 的动作分布。"""
        # 训练采样前先构造 actor feature，并缓存辅助头需要的中间量。
        actor_features, history_feature = self._actor_features(observations)
        self._last_actor_features = actor_features
        self._last_velocity_prediction = (
            self.velocity_estimator(history_feature) if self.velocity_estimator is not None else None
        )
        # actor 输出高斯分布均值，std 是可学习参数。
        mean = self.actor(actor_features)
        self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act(self, observations: torch.Tensor, **kwargs) -> torch.Tensor:
        """训练或采样动作时调用，通常会更新策略分布并返回动作。"""
        self.update_distribution(observations)
        return self.distribution.sample()

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        """部署/推理时调用，通常返回确定性动作均值。"""
        actor_features, _ = self._actor_features(observations)
        return self.actor(actor_features)

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        """critic 价值函数前向计算入口，用于估计当前观测的状态价值。"""
        # critic 走 critic_obs_segments，避免 policy obs 和 critic obs 维度不同时切错。
        history_feature = self.history_encoder(self._history(critic_observations, critic=True))
        return self.critic(torch.cat((critic_observations, history_feature), dim=-1))

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """get_actions_log_prob 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        return self.distribution.log_prob(actions).sum(dim=-1)

    def predict_velocity(self) -> torch.Tensor | None:
        """predict_velocity 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        return self._last_velocity_prediction

    def predict_terrain(self) -> torch.Tensor | None:
        """predict_terrain 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        # PPO loss 会在 update_distribution 后读取 terrain 预测；没有缓存时返回 None。
        if self.terrain_decoder is None or self._last_actor_features is None:
            return None
        return self.terrain_decoder(self._last_actor_features)

    def reset(self, dones=None) -> None:
        """环境或网络状态重置入口，用于清理隐藏状态、缓存或 episode 状态。"""
        pass

    @torch.no_grad()
    def clip_std(self, min=None, max=None) -> None:
        """clip_std 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        self.std.copy_(self.std.clip(min=min, max=max))

    @property
    def action_mean(self) -> torch.Tensor:
        """action_mean 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        """action_std 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        """entropy 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        return self.distribution.entropy().sum(dim=-1)

    @property
    def obs_segments(self):
        """obs_segments 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        return self._obs_segments

    @property
    def critic_obs_segments(self):
        """critic_obs_segments 函数，负责 parkour 任务中的对应计算或配置逻辑。"""
        return self._critic_obs_segments

    def export_as_onnx(self, observations: torch.Tensor, filedir: str) -> None:
        """把当前策略封装并导出为 ONNX，便于部署或跨框架推理。"""
        # 导出前切到 eval，避免 dropout/bn 等训练行为影响部署图。
        self.eval()
        os.makedirs(filedir, exist_ok=True)
        torch.onnx.export(
            self,
            observations,
            os.path.join(filedir, "actor.onnx"),
            input_names=["observations"],
            output_names=["actions"],
            opset_version=17,
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """神经网络前向传播入口，把输入张量变换成当前模块的输出。"""
        return self.act_inference(observations)


class PiePPO(PPO):
    """PPO with PIE velocity-estimation and terrain-reconstruction losses."""
    # 中文说明：PIE 策略对应的 PPO 扩展，额外处理感知辅助监督和策略更新细节。

    def __init__(
        self,
        *args,
        velocity_loss_coef: float = 1.0,
        velocity_loss_warmup_iters: int = 0,
        velocity_target_component: str = "base_lin_vel",
        velocity_dim: int = 3,
        terrain_reconstruction_loss_coef: float = 0.5,
        terrain_reconstruction_warmup_iters: int = 500,
        terrain_target_component: str = "terrain_height_scan",
        terrain_target_clip: float = 1.0,
        **kwargs,
    ):
        """内部辅助函数 `__init__`，用于拆分 parkour 主流程中的局部计算步骤。"""
        super().__init__(*args, **kwargs)
        # full_coef 是最终目标权重，训练早期可以通过 warmup 从 0 慢慢升上来。
        self._velocity_loss_full_coef = velocity_loss_coef
        self.velocity_loss_warmup_iters = velocity_loss_warmup_iters
        # velocity_target_component 指向 critic obs 中真实 base_lin_vel 等监督信号。
        self.velocity_target_component = velocity_target_component
        self.velocity_dim = velocity_dim
        # terrain reconstruction 用 height scan 当监督，帮助深度编码器学习几何。
        self._terrain_loss_full_coef = terrain_reconstruction_loss_coef
        self.terrain_reconstruction_warmup_iters = terrain_reconstruction_warmup_iters
        self.terrain_target_component = terrain_target_component
        self.terrain_target_clip = terrain_target_clip
        # 当前迭代实际使用的 loss 权重，每次 compute_losses 里按 warmup 更新。
        self.velocity_loss_coef = 0.0
        self.terrain_reconstruction_loss_coef = 0.0

    def _warmup(self, coefficient: float, iterations: int) -> float:
        """内部辅助函数 `_warmup`，用于拆分 parkour 主流程中的局部计算步骤。"""
        # iterations<=0 表示不做 warmup，第一轮就使用完整权重。
        if iterations <= 0:
            return coefficient
        # 当前训练迭代越接近 warmup_iters，系数越接近完整值。
        return coefficient * min(1.0, self.current_learning_iteration / iterations)

    def compute_losses(self, minibatch):
        """PPO 更新阶段的损失计算入口。"""
        # 先调用原 PPO，拿到 policy/value/entropy 等基础损失。
        losses, inter_vars, stats = super().compute_losses(minibatch)

        # 速度估计辅助损失：鼓励 history latent 保留真实 base 速度信息。
        self.velocity_loss_coef = self._warmup(
            self._velocity_loss_full_coef,
            self.velocity_loss_warmup_iters,
        )
        velocity_prediction = self.actor_critic.predict_velocity()
        if self.velocity_loss_coef > 0.0 and velocity_prediction is not None:
            # 从 critic_obs 中切出监督目标，critic_obs 通常包含比 policy_obs 更完整的真值信息。
            target_slice, target_shape = get_obs_slice(
                self.actor_critic.critic_obs_segments,
                self.velocity_target_component,
            )
            velocity_target = minibatch.critic_obs[..., target_slice].reshape(
                *minibatch.critic_obs.shape[:-1], math.prod(target_shape)
            )
            # 如果目标包含历史，只取最后 velocity_dim，也就是当前速度。
            velocity_target = velocity_target[..., -self.velocity_dim :].detach()
            losses["velocity_loss"] = F.mse_loss(velocity_prediction, velocity_target)
            stats["velocity_rmse"] = torch.sqrt(losses["velocity_loss"].detach())

        # 地形重建辅助损失：用真实 height scan 监督 actor feature 中的几何理解。
        self.terrain_reconstruction_loss_coef = self._warmup(
            self._terrain_loss_full_coef,
            self.terrain_reconstruction_warmup_iters,
        )
        terrain_prediction = self.actor_critic.predict_terrain()
        if self.terrain_reconstruction_loss_coef > 0.0 and terrain_prediction is not None:
            # 从 critic_obs 中取 terrain_height_scan 作为重建目标。
            target_slice, target_shape = get_obs_slice(
                self.actor_critic.critic_obs_segments,
                self.terrain_target_component,
            )
            terrain_target = minibatch.critic_obs[..., target_slice].reshape(
                *minibatch.critic_obs.shape[:-1], math.prod(target_shape)
            )
            # 如果 actor 只预测前方区域，就同步切出目标中的前方索引。
            if self.actor_critic.terrain_front_indices is not None:
                terrain_target = terrain_target.index_select(-1, self.actor_critic.terrain_front_indices)
            terrain_target = terrain_target.detach()
            # 裁剪极端高度，避免少数异常 ray/地形值主导 MSE。
            if self.terrain_target_clip > 0.0:
                terrain_target = terrain_target.clamp(-self.terrain_target_clip, self.terrain_target_clip)
            # 每个 minibatch 标准化目标，使重建 loss 更关注形状而不是绝对高度尺度。
            target_mean = terrain_target.mean()
            target_std = terrain_target.std().clamp_min(1e-6)
            terrain_target = (terrain_target - target_mean) / target_std
            losses["terrain_reconstruction_loss"] = F.mse_loss(terrain_prediction, terrain_target)
            stats["terrain_reconstruction_rmse"] = torch.sqrt(
                losses["terrain_reconstruction_loss"].detach()
            )

        return losses, inter_vars, stats


# OnPolicyRunner resolves algorithms by name from instinct_rl.algorithms.
algorithms.PiePPO = PiePPO
