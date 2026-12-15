from copy import deepcopy
import functools
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from isaacgymenvs.learning.networks.base_a2c_builder import BaseContinuousA2CNetwork, BaseMTBuilder


class PACOA2CBuilder(BaseMTBuilder):
    class Network(BaseContinuousA2CNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            action_dim = kwargs.pop('actions_num')
            obs_shape = kwargs.pop('input_shape')
            self.value_size = kwargs.pop('value_size', 1)

            unique_task_indices = torch.unique(kwargs.pop('task_indices'))
            task_embedding_dim = kwargs.pop('task_embedding_dim')
            true_obs_dim = obs_shape[0] - task_embedding_dim

            self.load_common_params(params)
            paco_cfg = params['paco']
            task_cfg = params['task_encoder']

            actor_args = {
                'input_size': true_obs_dim,
                'K': paco_cfg['K'],
                'D': paco_cfg['D'],
                'num_layers': paco_cfg['num_layers'],
                'initializer': paco_cfg.get('initializer', None),
                'activation': paco_cfg['activation'],
                'unique_task_indices': unique_task_indices,
                'fixed_sigma': self.fixed_sigma,
                'multi_head': paco_cfg['multi_head'],
            }
            task_encoder_args = {
                'input_size': task_embedding_dim,
                'task_encoder_bias': task_cfg['bias'],
                'task_encoder_batch_norm': task_cfg['batch_norm'],
                'task_encoder_layer_norm': task_cfg['layer_norm'],
            }

            if not self.separate:
                print("Building Shared Actor and Critic")
                self.actor = PACOSharedPPONetwork(action_dim, self.value_size, task_encoder_args, actor_args)
            else:
                print("Building Separate Actor")
                self.actor = PACOPPONetwork(action_dim, task_encoder_args, actor_args)

                print("Building Separate Critic")
                self.critic = PACOPPONetwork(self.value_size, task_encoder_args, deepcopy(actor_args))

            self._init_continuous_sigma(action_dim, head_in_dim=paco_cfg['D'])

    network_cls = Network


def _default_paco_initializers(kernel_initializer):
    if kernel_initializer is None:
        kernel_initializer = functools.partial(nn.init.orthogonal_, gain=nn.init.calculate_gain('relu'))
    last_kernel_initializer = functools.partial(nn.init.orthogonal_, gain=nn.init.calculate_gain('linear'))
    return kernel_initializer, last_kernel_initializer


class PACOSharedPPONetwork(nn.Module):
    def __init__(
        self,
        actor_output_dim: int,
        critic_output_dim: int,
        task_encoder_args: dict,
        network_args: dict,
    ):
        """Shared actor-critic PaCo network."""
        super().__init__()
        self.actor_output_dim = actor_output_dim
        self.critic_output_dim = critic_output_dim
        self.in_features = network_args['input_size']
        self.unique_task_indices = network_args['unique_task_indices']
        self.multi_head = network_args['multi_head']

        K = network_args['K']
        num_layers = network_args['num_layers']
        hidden_features = network_args['D']
        kernel_init, last_init = _default_paco_initializers(network_args['initializer'])

        print("Creating Task Encoder")
        self.task_encoder = TaskEncoder(K, task_encoder_args['input_size'], last_init)

        print("Creating Shared PaCO Network")
        self.comp_network = CompositionalEncodingNetwork(
            K, self.in_features, hidden_features, num_layers, hidden_features, kernel_init, last_init
        )

        if self.multi_head:
            n_contexts = len(self.unique_task_indices)
            self._actor_output_head = MultiHeadCompositionalLayer(
                n_contexts, K, hidden_features, actor_output_dim,
                activation=nn.Identity(), kernel_initializer=last_init,
            )
            self._critic_output_head = MultiHeadCompositionalLayer(
                n_contexts, K, hidden_features, critic_output_dim,
                activation=nn.Identity(), kernel_initializer=last_init,
            )
        else:
            self.actor_head = CompositionalLayer(
                K, hidden_features, actor_output_dim, activation=nn.Identity(), kernel_initializer=last_init
            )
            self.critic_head = CompositionalLayer(
                K, hidden_features, critic_output_dim, activation=nn.Identity(), kernel_initializer=last_init
            )

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        true_obs = obs[:, :self.in_features]
        task_embedding = obs[:, self.in_features:]

        w = self.task_encoder(task_embedding)
        reprs = self.comp_network(true_obs, w)

        if self.multi_head:
            task_indices = torch.argmax(task_embedding, dim=1)
            w_all = self.task_encoder.all_weights()
            actor_f = self._actor_output_head(reprs, w_all, task_indices)
            critic_f = self._critic_output_head(reprs, w_all, task_indices)
        else:
            actor_f = self.actor_head(reprs, w)
            critic_f = self.critic_head(reprs, w)
        return actor_f, critic_f


class PACOPPONetwork(nn.Module):
    def __init__(
        self,
        output_dim: int,
        task_encoder_args: dict,
        network_args: dict,
    ):
        """Separate actor or critic PaCo network."""
        super().__init__()
        self.output_dim = output_dim
        self.in_features = network_args['input_size']
        self.unique_task_indices = network_args['unique_task_indices']
        self.multi_head = network_args['multi_head']

        K = network_args['K']
        num_layers = network_args['num_layers']
        hidden_features = network_args['D']
        kernel_init, last_init = _default_paco_initializers(network_args['initializer'])

        print("Creating Task Encoder")
        self.task_encoder = TaskEncoder(K, task_encoder_args['input_size'], last_init)

        print("Creating PaCO Network")
        self.comp_network = CompositionalEncodingNetwork(
            K, self.in_features, hidden_features, num_layers, hidden_features, kernel_init, last_init
        )

        if self.multi_head:
            n_contexts = len(self.unique_task_indices)
            self._output_head = MultiHeadCompositionalLayer(
                n_contexts, K, hidden_features, output_dim,
                activation=nn.Identity(), kernel_initializer=last_init,
            )
        else:
            self.head = CompositionalLayer(
                K, hidden_features, output_dim, activation=nn.Identity(), kernel_initializer=last_init
            )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        true_obs = obs[:, :self.in_features]
        task_embedding = obs[:, self.in_features:]

        w = self.task_encoder(task_embedding)
        reprs = self.comp_network(true_obs, w)

        if self.multi_head:
            task_indices = torch.argmax(task_embedding, dim=1)
            w_all = self.task_encoder.all_weights()
            f = self._output_head(reprs, w_all, task_indices)
        else:
            f = self.head(reprs, w)
        return f


class TaskEncoder(nn.Module):
    """Maps one-hot task IDs to softmax compositional weights of shape (B, K)."""

    def __init__(self, output_dim: int, num_tasks: int, kernel_initializer=None):
        super().__init__()
        self._last_activation = nn.Softmax(dim=-1)
        self.embedding_layer = nn.Embedding(num_tasks, output_dim)
        if kernel_initializer is not None:
            kernel_initializer(self.embedding_layer.weight)
        else:
            nn.init.normal_(self.embedding_layer.weight)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        indices = torch.argmax(embedding, dim=-1).long()
        w = self.embedding_layer(indices)
        w = self._last_activation(w)
        return w

    def all_weights(self) -> torch.Tensor:
        return self._last_activation(self.embedding_layer.weight)


class CompositionalEncodingNetwork(nn.Module):
    def __init__(
        self,
        K: int,
        in_features: int,
        out_features: int,
        num_layers: int,
        hidden_features: int,
        kernel_initializer,
        last_kernel_initializer,
        bias: bool = True,
    ):
        super().__init__()
        layers = []
        current_in = in_features
        for _ in range(num_layers):
            layers.append(
                CompositionalLayer(
                    K=K,
                    in_features=current_in,
                    out_features=hidden_features,
                    bias=bias,
                    kernel_initializer=kernel_initializer,
                )
            )
            current_in = hidden_features
        self.compositional_layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        current = x
        for layer in self.compositional_layers:
            current = layer(current, w)
        return current


class MultiHeadCompositionalLayer(nn.Module):
    """Task-indexed batched CompositionalLayer computed via bmm (zero CPU syncs)."""

    def __init__(
        self,
        num_tasks: int,
        K: int,
        in_features: int,
        out_features: int,
        activation=F.relu,
        bias: bool = True,
        kernel_initializer=None,
        bias_init_value: float = 0.0,
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.K = K
        self.in_features = in_features
        self.out_features = out_features
        self._activation = activation

        v_hat = torch.empty(num_tasks, K, out_features, in_features)
        for t in range(num_tasks):
            base = torch.empty(out_features, in_features)
            kernel_initializer(base)
            v_hat[t] = base.unsqueeze(0).expand(K, -1, -1)
        self.V_hat = nn.Parameter(v_hat)

        if bias:
            self.b_hat = nn.Parameter(torch.full((num_tasks, K, out_features), bias_init_value))
        else:
            self.b_hat = None

    def forward(self, x: torch.Tensor, w_all: torch.Tensor, task_indices: torch.Tensor) -> torch.Tensor:
        # Compose the T per-task weight matrices (T, out, in) FIRST before gathering by task_indices
        v_flat = self.V_hat.reshape(self.num_tasks, self.K, self.out_features * self.in_features)
        w_eff_all = torch.bmm(w_all.unsqueeze(1), v_flat).reshape(self.num_tasks, self.out_features, self.in_features)
        w_eff = w_eff_all[task_indices]
        out = torch.bmm(w_eff, x.unsqueeze(-1)).squeeze(-1)
        if self.b_hat is not None:
            b_eff_all = torch.bmm(w_all.unsqueeze(1), self.b_hat).squeeze(1)
            out = out + b_eff_all[task_indices]
        out = self._activation(out)
        return out


# Adapted from https://github.com/TToTMooN/alf/blob/cd87d4e169db86917a7c7deb523e030dad78d7ea/alf/layers.py#L798
class CompositionalLayer(nn.Module):
    def __init__(
        self,
        K: int,
        in_features: int,
        out_features: int,
        activation=F.relu,
        bias: bool = True,
        kernel_initializer=None,
        bias_init_value: float = 0.0,
    ):
        """Composes K basis linear layers via weights w: y = act(x @ (sum_k w_k V_k)^T + sum_k w_k b_k)."""
        super().__init__()
        self.K = K
        self.in_features = in_features
        self.out_features = out_features
        self._activation = activation

        # Store as canonical C-contiguous (K, in_features, out_features) so baddbmm avoids
        # .transpose(1, 2) and param/grad strides match for fused Adam when out_features == 1.
        base = torch.empty(out_features, in_features)
        kernel_initializer(base)
        v_hat = torch.empty(K, in_features, out_features)
        v_hat.copy_(base.t().unsqueeze(0))
        self.V_hat = nn.Parameter(v_hat)

        if bias:
            self.b_hat = nn.Parameter(torch.full((K, out_features), bias_init_value))
        else:
            self.b_hat = None

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x_exp = x.unsqueeze(0).expand(self.K, *x.shape)
        if self.b_hat is not None:
            y = torch.baddbmm(self.b_hat.unsqueeze(1), x_exp, self.V_hat)
        else:
            y = torch.bmm(x_exp, self.V_hat)
        y = y.transpose(0, 1)  # (B, K, out_features)

        if w is not None:
            y = torch.bmm(w.unsqueeze(1), y).squeeze(1)
        else:
            y = y.sum(dim=1)

        y = self._activation(y)
        return y

    @property
    def weight(self):
        return self.V_hat

    @property
    def bias(self):
        return self.b_hat

    def __repr__(self):
        return super().__repr__() + f"({self.in_features}, {self.out_features}, K={self.K})"
