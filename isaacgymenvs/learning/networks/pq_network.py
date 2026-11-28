import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(
        self,
        is_residual_network: bool,
        action_space_type: str,
        num_bins_per_dim: int,
        in_features: int,
        output_dim: int,
        num_blocks: int,
        hidden_features: int,
        norm_input: bool,
    ):
        """LayerNorm + ELU residual Q-network modeled after ACME's LayerNormAndResidualMLP."""
        super().__init__()

        self.in_features = in_features
        self.output_dim = output_dim
        self.action_space_type = action_space_type
        self.num_bins_per_dim = num_bins_per_dim if action_space_type == "multi_discrete" else None

        layers = []
        if in_features != hidden_features:
            projection = nn.Linear(in_features, hidden_features)
            nn.init.orthogonal_(projection.weight, np.sqrt(2))
            nn.init.constant_(projection.bias, 0)
            norm_layer = nn.BatchNorm1d(hidden_features) if norm_input else nn.LayerNorm(hidden_features)
            layers.extend([projection, nn.ELU(), norm_layer])

        for _ in range(num_blocks - 1):
            layers.append(Block(hidden_features, is_residual_network, num_layers_in_block=2))

        out_layer = nn.Linear(hidden_features, output_dim)
        nn.init.orthogonal_(out_layer.weight, np.sqrt(2))
        nn.init.constant_(out_layer.bias, 0)
        layers.extend([nn.ELU(), out_layer])

        self.Q = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.Q(obs)
        if self.action_space_type == "multi_discrete":
            action_dim = self.output_dim // self.num_bins_per_dim
            x = x.view(-1, action_dim, self.num_bins_per_dim)
        return x


class Block(nn.Module):
    def __init__(self, hidden_features: int, use_residual: bool, num_layers_in_block: int = 2):
        """Residual block with LayerNorm after each activation and at the block output."""
        super().__init__()
        self.use_residual = use_residual

        layers = []
        for i in range(num_layers_in_block):
            linear = nn.Linear(hidden_features, hidden_features)
            nn.init.orthogonal_(linear.weight, np.sqrt(2))
            nn.init.constant_(linear.bias, 0)
            layers.append(linear)
            if i < num_layers_in_block - 1:
                layers.append(nn.ELU())
                layers.append(nn.LayerNorm(hidden_features))

        self.layers = nn.Sequential(*layers)
        self._layer_norm = nn.LayerNorm(hidden_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layers(x)
        if self.use_residual:
            out = out + x
        out = self._layer_norm(out)
        return out
