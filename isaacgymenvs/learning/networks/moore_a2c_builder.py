import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

from rl_games.algos_torch import network_builder

from isaacgymenvs.learning.networks.base_a2c_builder import (
    BaseContinuousA2CNetwork,
    BaseMTBuilder,
    MultiHeadMLP,
)
import isaacgymenvs.learning.networks.moe_layer as moe_layer

from typing import List, Tuple


def _build_sh_head(in_features: int, hidden_units: List[int], output_dim: int, activation: nn.Module, act_name: str) -> nn.Module:
    """Build a single-head MLP with `hidden_units` hidden layers followed by a linear output layer."""
    act_key = (act_name or 'linear').lower()
    hidden_gain = (
        nn.init.calculate_gain(act_key)
        if act_key in ('relu', 'tanh', 'sigmoid', 'selu', 'leaky_relu')
        else 1.0
    )
    layers = []
    cur_dim = in_features
    for u in hidden_units:
        lin = nn.Linear(cur_dim, u)
        nn.init.xavier_uniform_(lin.weight, gain=hidden_gain)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        layers.append(deepcopy(activation))
        cur_dim = u
    out_layer = nn.Linear(cur_dim, output_dim)
    nn.init.xavier_uniform_(out_layer.weight, gain=1.0)
    nn.init.zeros_(out_layer.bias)
    layers.append(out_layer)
    return nn.Sequential(*layers)


class MOOREA2CBuilder(BaseMTBuilder):
    class Network(BaseContinuousA2CNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            action_dim = kwargs.pop('actions_num')
            obs_shape = kwargs.pop('input_shape')
            self.value_size = kwargs.pop('value_size', 1)

            unique_task_indices = torch.unique(kwargs.pop('task_indices'))
            task_embedding_dim = kwargs.pop('task_embedding_dim')
            kwargs.pop('device', None)
            true_obs_dim = obs_shape[0] - task_embedding_dim

            self.load_common_params(params)
            moore_cfg = params['moore']
            head_cfg = params['head']
            task_cfg = params['task_encoder']
            is_d2rl = moore_cfg.get('d2rl', False)
            norm_only_first = moore_cfg.get('norm_only_first_layer', False)

            actor_args = {
                'input_size': true_obs_dim,
                'num_experts': moore_cfg['num_experts'],
                'D': moore_cfg['D'],
                'num_layers': moore_cfg['num_layers'],
                'activation': moore_cfg['activation'],
                'norm_func_name': self.normalization,
                'dense_func': torch.nn.Linear,
                'd2rl': is_d2rl,
                'norm_only_first_layer': norm_only_first,
                'unique_task_indices': unique_task_indices,
                'fixed_sigma': self.fixed_sigma,
                'multi_head': moore_cfg['multi_head'],
                'agg_activation': moore_cfg.get('agg_activation', ['relu', 'relu']),
            }
            task_encoder_args = {
                'input_size': task_embedding_dim,
                'units': task_cfg['units'],
                'activation': task_cfg['activation'],
                'norm_func_name': self.normalization,
                'dense_func': torch.nn.Linear,
                'd2rl': is_d2rl,
                'norm_only_first_layer': norm_only_first,
                'task_encoder_bias': task_cfg['bias'],
            }
            head_args = {
                'units': list(head_cfg.get('units', [])),
                'activation': head_cfg.get('activation', 'relu'),
                'initializer': head_cfg.get('initializer', {'name': 'xavier_uniform'}),
            }

            if not self.separate:
                print("Building Shared Actor and Critic")
                self.actor = MOORESharedPPONetwork(
                    action_dim, self.value_size, task_encoder_args, task_cfg['bias'],
                    moore_cfg['num_experts'], true_obs_dim, moore_cfg['num_layers'], moore_cfg['D'],
                    unique_task_indices, moore_cfg['multi_head'], actor_args['agg_activation'], self.fixed_sigma,
                    head_args=head_args,
                )
            else:
                print("Building Separate Actor")
                self.actor = MOOREPPONetwork(action_dim, task_encoder_args.copy(), actor_args, head_args)

                print("Building Separate Critic")
                self.critic = MOOREPPONetwork(self.value_size, task_encoder_args.copy(), actor_args, head_args)

            self._init_continuous_sigma(action_dim, head_in_dim=moore_cfg['D'])

    network_cls = Network
    

class MOOREPPONetwork(network_builder.NetworkBuilder.BaseNetwork):
    def __init__(
        self,
        output_dim: int,
        task_encoder_args,
        network_args,
        head_args,
    ):
        """Class to implement the MOORE actor or critic network.
        """
        super().__init__()

        self.output_dim = output_dim

        self.in_features = network_args['input_size']
        num_experts = network_args['num_experts']
        num_layers = network_args['num_layers']
        hidden_features = network_args['D']
        self.unique_task_indices = network_args['unique_task_indices']
        self.multi_head = network_args['multi_head']
        self.agg_activation = network_args['agg_activation']

        self.phi = moe_layer.FeedForward(num_experts, self.in_features, hidden_features, num_layers, hidden_features)
        for i in range(num_layers):
            if hasattr(self.phi._model[i], 'weight'):
                nn.init.xavier_uniform_(self.phi._model[i].weight, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(self.phi._model[-1].weight, gain=nn.init.calculate_gain('linear'))

        self.orthogonal_layer = OrthogonalLayer1D()

        self.task_encoder = TaskEncoder(num_experts, task_encoder_args)

        head_units = list(head_args.get('units', []))
        head_act_name = head_args.get('activation', 'relu')
        head_act = self.activations_factory.create(head_act_name)

        if self.multi_head:
            n_contexts = len(self.unique_task_indices)
            self._output_head = MultiHeadMLP(
                n_contexts, hidden_features, head_units, output_dim,
                activation=head_act, act_name=head_act_name,
            )
        else:
            self.head = _build_sh_head(
                hidden_features + task_encoder_args['input_size'],
                head_units, output_dim, head_act, head_act_name,
            )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        real_obs = obs[:,:self.in_features]
        task_embedding = obs[:,self.in_features:]

        w = self.task_encoder(task_embedding).unsqueeze(1)
        # (B, 1, num_experts)

        reprs = self.phi(real_obs)
        # (num_experts, B, D)
        ortho_reprs = self.orthogonal_layer(reprs)
        # (num_experts, B, D) 
        ortho_reprs = ortho_reprs.permute(1, 0, 2)
        # (B, D, num_experts)

        # activation before aggregation
        if not self.agg_activation[0].lower() == "linear":
            ortho_reprs = getattr(F, self.agg_activation[0].lower())(ortho_reprs)
        
        ortho_reprs = w @ ortho_reprs
        # (B, 1, num_experts) @ (B, num_experts, D) -> (B, 1, D)
        ortho_reprs = ortho_reprs.squeeze(1)
        # (B, D)
        if not self.agg_activation[1].lower() == "linear":
            ortho_reprs = getattr(F, self.agg_activation[1].lower())(ortho_reprs)
        # (B, D)
        
        if self.multi_head:
            task_indices = torch.argmax(task_embedding, dim=1)
            f = self._output_head(ortho_reprs, task_indices)
        else:
            """
            in the single head case,
            we condition the output head on the context by concatenating the context (one-hot task embedding) to the output of the representation block
            """ 
            inp = torch.cat([ortho_reprs, task_embedding.float()], dim=1)
            f = self.head(inp)
    
        return f
    
class MOORESharedPPONetwork(network_builder.NetworkBuilder.BaseNetwork):
    def __init__(
        self,
        actor_output_dim: int,
        critic_output_dim: int,
        task_encoder_args,
        task_encoder_bias: bool,
        num_experts: int,
        in_features: int,
        num_layers: int,
        hidden_features: int,
        unique_task_indices: torch.Tensor,
        multi_head: bool,
        agg_activation: List[str],
        fixed_sigma: bool,
        head_args=None,
    ):
        """Class to implement the MOORE actor or critic network.
        """
        super().__init__()

        self.in_features = in_features  
        self.actor_output_dim = actor_output_dim
        self.critic_output_dim = critic_output_dim
        self.unique_task_indices = unique_task_indices
        self.agg_activation = agg_activation
        self.multi_head = multi_head

        self.phi = moe_layer.FeedForward(num_experts, in_features, hidden_features, num_layers, hidden_features)
        for i in range(num_layers):
            if hasattr(self.phi._model[i], 'weight'):
                nn.init.xavier_uniform_(self.phi._model[i].weight, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(self.phi._model[-1].weight, gain=nn.init.calculate_gain('linear'))

        self.orthogonal_layer = OrthogonalLayer1D()

        self.task_encoder = TaskEncoder(num_experts, task_encoder_args)

        n_contexts = len(unique_task_indices)
        self.m = {}
        for i in range(n_contexts):
            self.m[self.unique_task_indices[i].item()] = i

        head_args = head_args or {}
        head_units = list(head_args.get('units', []))
        head_act_name = head_args.get('activation', 'relu')
        head_act = self.activations_factory.create(head_act_name)

        if self.multi_head:
            self._actor_output_head = MultiHeadMLP(
                n_contexts, hidden_features, head_units, actor_output_dim,
                activation=head_act, act_name=head_act_name,
            )
            self._critic_output_head = MultiHeadMLP(
                n_contexts, hidden_features, head_units, critic_output_dim,
                activation=deepcopy(head_act), act_name=head_act_name,
            )
        else:
            in_dim = hidden_features + task_encoder_args['input_size']
            self.actor_head = _build_sh_head(in_dim, head_units, actor_output_dim, head_act, head_act_name)
            self.critic_head = _build_sh_head(in_dim, head_units, critic_output_dim, head_act, head_act_name)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        real_obs = obs[:,:self.in_features]
        task_embedding = obs[:,self.in_features:]

        w = self.task_encoder(task_embedding).unsqueeze(1)
        # (B, 1, num_experts)
        
        reprs = self.phi(real_obs)
        # (num_experts, B, D)
        ortho_reprs = self.orthogonal_layer(reprs)
        # (num_experts, B, D) 
        ortho_reprs = ortho_reprs.permute(1, 0, 2)
        # (B, D, num_experts)

        # activation before aggregation
        if not self.agg_activation[0].lower() == "linear":
            ortho_reprs = getattr(F, self.agg_activation[0].lower())(ortho_reprs)
        
        ortho_reprs = w @ ortho_reprs
        # (B, 1, num_experts) @ (B, num_experts, D) -> (B, 1, D)
        ortho_reprs = ortho_reprs.squeeze(1)
        # (B, D)
        if not self.agg_activation[1].lower() == "linear":
            ortho_reprs = getattr(F, self.agg_activation[1].lower())(ortho_reprs)
        # (B, D)
        
        if self.multi_head:
            task_indices = torch.argmax(task_embedding, dim=1)
            f_mu = self._actor_output_head(ortho_reprs, task_indices)
            f_values = self._critic_output_head(ortho_reprs, task_indices)
        else:
            """
            in the single head case,
            we condition the output head on the context by concatenating the context (one-hot task embedding) to the output of the representation block
            """ 
            inp = torch.cat([ortho_reprs, task_embedding], dim=1)
            f_mu = self.actor_head(inp)
            f_values = self.critic_head(inp)
    
        return f_mu, f_values

    
class TaskEncoder(network_builder.NetworkBuilder.BaseNetwork):
    """
    Task encoder encodes the task embedding though a MLP.
    """
    def __init__(self, output_dim, mlp_args):
        super().__init__()
        task_encoder_bias = mlp_args.pop('task_encoder_bias')
        if len(mlp_args['units']) == 0:
            self.mlp = nn.Sequential(
                nn.Linear(mlp_args['input_size'], output_dim, bias=task_encoder_bias)
            )
            nn.init.xavier_uniform_(self.mlp[0].weight, gain=nn.init.calculate_gain('linear'))
        else:
            self.mlp = self._build_mlp(**mlp_args)
            last_layer_dim = list(self.mlp.children())[-2].out_features
            
            # Convert existing layers to have no bias if task_encoder_bias is False and initialize weights
            for layer in self.mlp:
                if isinstance(layer, nn.Linear):
                    if not task_encoder_bias:
                        layer.bias = None
                    nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('relu'))
            
            # create final layer
            final_layer = nn.Linear(last_layer_dim, output_dim, bias=task_encoder_bias)
            nn.init.xavier_uniform_(final_layer.weight, gain=nn.init.calculate_gain('linear'))
            
            # Add final layer
            self.mlp = nn.Sequential(
                *list(self.mlp.children()), 
                final_layer
            )
        self.register_buffer("_task_eye", torch.eye(mlp_args['input_size']), persistent=False)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        # Evaluate task encoder on the T unique one-hot task vectors once per forward pass
        all_weights = self.mlp(self._task_eye)
        task_indices = torch.argmax(embedding, dim=-1)
        return all_weights[task_indices]

class OrthogonalLayer1D(nn.Module):

    """
        OrthogonalLayer1D make the outputs of each unit of the previous sub-layer orthogonal to each other.
        Orthogonalization is performed using Gram-Schmidt orthogonalization.
    """

    def __init__(self):
        super(OrthogonalLayer1D, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classical Gram-Schmidt orthogonalization in contiguous (E, B, D) layout."""
        basis = [F.normalize(x[0], dim=-1, eps=1e-12)]
        for i in range(1, x.shape[0]):
            v = x[i]
            proj = (v * basis[0]).sum(dim=-1, keepdim=True) * basis[0]
            for u in basis[1:]:
                proj = proj + (v * u).sum(dim=-1, keepdim=True) * u
            w = v - proj
            basis.append(F.normalize(w, dim=-1, eps=1e-12))
        out = torch.stack(basis, dim=0)
        return out

        # Previous Gram-Schmidt implementation (kept for reference):
        # x1 = torch.transpose(x, 0, 1)
        # basis = torch.unsqueeze(x1[:, 0, :] / (torch.unsqueeze(torch.linalg.norm(x1[:, 0, :], axis=1), 1)), 1)
        # for i in range(1, x1.shape[1]):
        #     v = x1[:, i, :]
        #     v = torch.unsqueeze(v, 1)
        #     w = v - torch.matmul(torch.matmul(v, torch.transpose(basis, 2, 1)), basis)
        #     wnorm = w / (torch.unsqueeze(torch.linalg.norm(w, axis=2), 2))
        #     basis = torch.cat([basis, wnorm], axis=1)
        # basis = torch.transpose(basis, 0, 1)
        # return basis