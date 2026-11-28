# Adapted from MTRL (https://github.com/facebookresearch/mtrl)
"""Soft routing network and MLP from "Multi-Task Reinforcement Learning with Soft Modularization"
(https://arxiv.org/pdf/2003.13661).
"""
from typing import List, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from rl_games.algos_torch import network_builder
from isaacgymenvs.learning.networks import moe_layer


def weight_init_linear(m: nn.Module):
    nn.init.xavier_uniform_(m.weight)
    nn.init.zeros_(m.bias)


def weight_init_conv(m: nn.Module):
    m.weight.data.fill_(0.0)
    if hasattr(m.bias, "data"):
        m.bias.data.fill_(0.0)
    mid = m.weight.size(2) // 2
    gain = nn.init.calculate_gain("relu")
    nn.init.orthogonal_(m.weight.data[:, :, mid, mid], gain)


def weight_init_moe_layer(m: nn.Module):
    for i in range(m.weight.shape[0]):
        nn.init.xavier_uniform_(m.weight[i])
    nn.init.zeros_(m.bias)


def weight_init(m: nn.Module):
    """Custom weight init for Linear, Conv2D, and MoE Linear layers."""
    if isinstance(m, nn.Linear):
        weight_init_linear(m)
    elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        weight_init_conv(m)
    elif isinstance(m, moe_layer.Linear):
        weight_init_moe_layer(m)


class TaskEncoder(network_builder.NetworkBuilder.BaseNetwork):
    """Encodes the one-hot task embedding via an MLP."""

    def __init__(self, D: int, **mlp_args):
        super().__init__()
        if len(mlp_args['units']) == 0:
            self.mlp = nn.Sequential(nn.Linear(mlp_args['input_size'], D), nn.ReLU())
        else:
            mlp = self._build_mlp(**mlp_args)
            last_layer = list(mlp.children())[-2].out_features
            self.mlp = nn.Sequential(*list(mlp.children()), nn.Linear(last_layer, D))
        self.register_buffer("_task_eye", torch.eye(mlp_args['input_size']), persistent=False)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        # Evaluate task encoder on the T unique one-hot task vectors once per forward pass
        all_embeds = self.mlp(self._task_eye)
        task_indices = torch.argmax(embedding, dim=-1)
        return all_embeds[task_indices]


class Encoder(network_builder.NetworkBuilder.BaseNetwork):
    """Encodes the state observation via an MLP."""

    def __init__(self, D: int, **mlp_args):
        super().__init__()
        mlp = self._build_mlp(**mlp_args)
        last_layer = list(mlp.children())[-2].out_features
        self.mlp = nn.Sequential(*list(mlp.children()), nn.Linear(last_layer, D))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.mlp(inp)


class SoftModularizedMLP(nn.Module):
    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        num_layers: int,
        hidden_features: int,
        bias: bool = True,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        for _ in range(num_layers - 1):
            linear = moe_layer.Linear(
                num_experts=num_experts,
                in_features=hidden_features,
                out_features=hidden_features,
                bias=bias,
            )
            layers.append(nn.Sequential(linear, nn.ReLU()))

        layers.append(
            moe_layer.Linear(
                num_experts=num_experts,
                in_features=hidden_features,
                out_features=out_features,
                bias=bias,
            )
        )
        self.layers = nn.ModuleList(layers)
        self.routing_network = RoutingNetwork(
            hidden_features=hidden_features,
            num_layers=num_layers - 1,
            num_experts_per_layer=num_experts,
        )

    def forward(self, f: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        # (num_layers - 1, B, num_experts, num_experts)
        probs = self.routing_network(inp)

        x = inp
        for index, layer in enumerate(self.layers[:-1]):
            p = probs[index]
            x = layer(x)
            # Batched routing contraction: (B, E_out, E_in) @ (B, E_in, D) -> (E_out, B, D)
            x = torch.bmm(p, x.transpose(0, 1)).transpose(0, 1)

        out = self.layers[-1](x).sum(dim=0)
        return out


class SoftModularizedMLPWrapper(SoftModularizedMLP):
    def __init__(self, output_dim: int, task_encoder_args: dict, state_encoder_args: dict, network_args: dict):
        super().__init__(
            num_experts=network_args['num_experts'],
            in_features=network_args['input_size'],
            out_features=output_dim,
            num_layers=network_args['num_layers'],
            hidden_features=network_args['D'],
        )
        self.task_encoder = TaskEncoder(network_args['D'], **task_encoder_args)
        self.encoder = Encoder(network_args['D'], **state_encoder_args)
        self.task_embedding_dim = task_encoder_args['input_size']

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        true_obs = obs[:, :-self.task_embedding_dim]
        task_embedding = obs[:, -self.task_embedding_dim:]

        f_obs = self.encoder(true_obs)
        z = self.task_encoder(task_embedding)
        output = super().forward(f_obs, f_obs * z)
        return output


class SharedPPOSoftModularizedMLP(nn.Module):
    def __init__(
        self,
        actor_output_dim: int,
        critic_output_dim: int,
        task_encoder_args: dict,
        state_encoder_args: dict,
        network_args: dict,
    ):
        super().__init__()
        self.task_embedding_dim = task_encoder_args['input_size']
        num_experts = network_args['num_experts']
        num_layers = network_args['num_layers']
        hidden_features = network_args['D']

        self.task_encoder = TaskEncoder(hidden_features, **task_encoder_args)
        self.state_encoder = Encoder(hidden_features, **state_encoder_args)

        layers: List[nn.Module] = []
        for _ in range(num_layers - 1):
            linear = moe_layer.Linear(
                num_experts=num_experts,
                in_features=hidden_features,
                out_features=hidden_features,
                bias=True,
            )
            layers.append(nn.Sequential(linear, nn.ReLU()))

        self.actor_head = moe_layer.Linear(
            num_experts=num_experts,
            in_features=hidden_features,
            out_features=actor_output_dim,
        )
        self.critic_head = moe_layer.Linear(
            num_experts=num_experts,
            in_features=hidden_features,
            out_features=critic_output_dim,
        )
        self.layers = nn.ModuleList(layers)
        self.routing_network = RoutingNetwork(
            hidden_features=hidden_features,
            num_layers=num_layers - 1,
            num_experts_per_layer=num_experts,
        )

    def forward(self, inp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        obs = inp[:, :-self.task_embedding_dim]
        task_embedding = inp[:, -self.task_embedding_dim:]

        f_obs = self.state_encoder(obs)
        z = self.task_encoder(task_embedding)
        probs = self.routing_network(f_obs * z)

        x = f_obs
        for index, layer in enumerate(self.layers[:-1]):
            p = probs[index]
            x = layer(x)
            x = torch.bmm(p, x.transpose(0, 1)).transpose(0, 1)

        mu = self.actor_head(x).sum(dim=0)
        values = self.critic_head(x).sum(dim=0)
        return mu, values


class RoutingNetwork(nn.Module):
    def __init__(
        self,
        hidden_features: int,
        num_experts_per_layer: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.num_experts_per_layer = num_experts_per_layer
        self.W_d = nn.ModuleList(
            [nn.Linear(hidden_features, num_experts_per_layer ** 2) for _ in range(num_layers)]
        )
        self.W_u = nn.ModuleList(
            [nn.Linear(num_experts_per_layer ** 2, hidden_features) for _ in range(num_layers - 1)]
        )
        self._softmax = nn.Softmax(dim=2)

    def _process_logprob(self, logprob: torch.Tensor) -> torch.Tensor:
        logprob = logprob.reshape(logprob.shape[0], self.num_experts_per_layer, self.num_experts_per_layer)
        prob = self._softmax(logprob)
        return prob

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        p = self.W_d[0](F.relu(inp))
        probs = [p]
        for W_u, W_d in zip(self.W_u, self.W_d[1:]):
            p = W_d(F.relu(W_u(probs[-1]) * inp))
            probs.append(p)
        prob_tensor = torch.stack([self._process_logprob(lp) for lp in probs], dim=0)
        return prob_tensor
