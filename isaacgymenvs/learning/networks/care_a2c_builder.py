import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

from rl_games.algos_torch import network_builder

from isaacgymenvs.learning.networks.base_a2c_builder import (
    BaseContinuousA2CNetwork,
    BaseMTBuilder,
    MultiHeadLinear,
)
import isaacgymenvs.learning.networks.moe_layer as moe_layer
from isaacgymenvs.learning.networks.soft_modularized_network import weight_init

from typing import List, Tuple


class CAREA2CBuilder(BaseMTBuilder):
    class Network(BaseContinuousA2CNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            action_dim = kwargs.pop('actions_num')
            obs_shape = kwargs.pop('input_shape')
            self.value_size = kwargs.pop('value_size', 1)

            unique_task_indices = torch.unique(kwargs.pop('task_indices'))
            task_embedding_dim = kwargs.pop('task_embedding_dim')
            ordered_task_names = kwargs.pop('ordered_task_names')
            kwargs.pop('device', None)
            true_obs_dim = obs_shape[0] - task_embedding_dim

            self.load_common_params(params)
            enc_cfg = params['encoder']
            ctx_cfg = params['context_encoder']
            attn_cfg = params['attention']
            care_cfg = params['care']
            enc_d2rl = enc_cfg.get('d2rl', False)

            encoder_args = {
                'input_size': true_obs_dim,
                'num_experts': enc_cfg['num_experts'],
                'D': enc_cfg['D'],
                'num_layers': enc_cfg['num_layers'],
                'activation': enc_cfg['activation'],
                'norm_func_name': self.normalization,
                'dense_func': torch.nn.Linear,
                'd2rl': enc_d2rl,
                'norm_only_first_layer': enc_cfg.get('norm_only_first_layer', False),
                'temperature': enc_cfg['temperature'],
            }
            context_encoder_args = {
                'input_size': None,
                'units': ctx_cfg['units'],
                'activation': ctx_cfg['activation'],
                'dense_func': torch.nn.Linear,
                'context_encoder_bias': ctx_cfg['bias'],
                'path_to_load_from': ctx_cfg['path_to_load_from'],
                'ordered_task_names': ordered_task_names,
            }
            attention_args = {
                'input_size': enc_cfg['D'],
                'units': attn_cfg['units'],
                'activation': attn_cfg['activation'],
                'dense_func': torch.nn.Linear,
                'd2rl': enc_d2rl,
                'initializer': attn_cfg['initializer'],
            }
            network_args = {
                'input_size': enc_cfg['D'] + ctx_cfg['units'][-1],
                'units': care_cfg['units'],
                'activation': care_cfg['activation'],
                'dense_func': torch.nn.Linear,
                'd2rl': enc_d2rl,
                'initializer': care_cfg['initializer'],
                'multi_head': enc_cfg['multi_head'],
                'unique_task_indices': unique_task_indices,
            }

            if not self.separate:
                raise NotImplementedError("Shared Actor-Critic network not implemented yet")

            print("Building Separate Actor")
            self.actor = CAREPPONetwork(
                action_dim, context_encoder_args.copy(), encoder_args.copy(), attention_args.copy(), network_args.copy()
            )
            print("Building Separate Critic")
            self.critic = CAREPPONetwork(
                self.value_size, context_encoder_args.copy(), encoder_args.copy(), attention_args.copy(), network_args.copy()
            )

            self._init_continuous_sigma(action_dim, head_in_dim=enc_cfg['D'])

    network_cls = Network
    

class CAREPPONetwork(network_builder.NetworkBuilder.BaseNetwork):
    def __init__(
        self,
        output_dim: int,
        context_encoder_args,
        encoder_args,
        attention_args,
        network_args,
        n_head_layers: int = 0,
        n_head_D: int = 128
    ):
        """Class to implement the CARE actor or critic network.
        """
        super().__init__()

        self.output_dim = output_dim

        self.in_features = encoder_args['input_size']
        num_experts = encoder_args['num_experts']
        num_layers = encoder_args['num_layers']
        hidden_features = encoder_args['D']
        self.temperature = encoder_args['temperature']
        
        self.unique_task_indices = network_args.pop('unique_task_indices')
        self.multi_head = network_args.pop('multi_head')
        self.network_init = network_args.pop('initializer')

        self.phi = moe_layer.FeedForward(num_experts, self.in_features, hidden_features, num_layers, hidden_features)
        for i in range(num_layers):
            if hasattr(self.phi._model[i], 'weight'):
                nn.init.xavier_uniform_(self.phi._model[i].weight, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(self.phi._model[-1].weight, gain=nn.init.calculate_gain('linear'))

        self.context_encoder = ContextEncoder(context_encoder_args)

        self.attention_initializer = attention_args.pop('initializer')
        self.attention_mlp = self._build_mlp(**attention_args)
        self.attention_mlp.apply(weight_init)

        self.network = self._build_mlp(**network_args)
        self.network.apply(weight_init)

        n_contexts = len(self.unique_task_indices)
        if self.multi_head:
            self._output_head = MultiHeadLinear(n_contexts, network_args['units'][-1], output_dim)
        else:
            self.head = nn.Linear(network_args['units'][-1], output_dim)
            nn.init.xavier_uniform_(self.head.weight, gain=nn.init.calculate_gain('linear'))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        true_obs = obs[:,:self.in_features]
        task_embedding = obs[:,self.in_features:].long()

        task_indices = torch.argmax(task_embedding, dim=1)
        # (B,) Get the task indices from one-hot embeddings

        z_context = self.context_encoder(task_indices).unsqueeze(1)
        # (B, 1, D)

        reprs = self.phi(true_obs)
        # (num_experts, B, D)
        reprs = reprs.permute(1, 2, 0)
        # (B, D, num_experts)

        # compute attention between context and encoder representations
        attn_scores = z_context.detach() @ reprs
        # (B, 1, D) @ (B, D, num_experts) -> (B, 1, num_experts)
        attn_scores = attn_scores.squeeze(1)
        # (B, num_experts)
        alphas = F.softmax(attn_scores / self.temperature, dim=1)  
        # (B, num_experts)

        # weighted sum of encoder representations
        z_enc = reprs @ alphas.unsqueeze(2)
        # (B, D, num_experts) @ (B, num_experts, 1) -> (B, D, 1)
        z_enc = z_enc.squeeze(-1)
        # (B, D)

        # pass through MLP
        z_enc = self.attention_mlp(z_enc)
        # (B, D)

        z_obs = torch.cat([z_enc, z_context.squeeze(1)], dim=1)
        # (B, 2*D)

        z_obs = self.network(z_obs)
        # (B, self.network out dim)

        if self.multi_head:
            f = self._output_head(z_obs, task_indices)
        else:
            f = self.head(z_obs)
    
        return f

import json
class ContextEncoder(network_builder.NetworkBuilder.BaseNetwork):
    """
    Context encoder encodes the task embedding though a MLP.
    """
    def __init__(self, mlp_args):
        super().__init__()

        context_encoder_bias:bool = mlp_args.pop('context_encoder_bias')
        path_to_load_from = mlp_args.pop('path_to_load_from')
        ordered_task_names:List[str] = mlp_args.pop('ordered_task_names')

        with open(path_to_load_from) as f:
            metadata = json.load(f) 
        
        pretrained_embedding = torch.Tensor(
            [metadata[task] for task in ordered_task_names]
        )
        
        num_embeddings = pretrained_embedding.shape[0]
        if num_embeddings != len(ordered_task_names):
            raise ValueError(f"Number of tasks in metadata {len(ordered_task_names)} does not match number of tasks in ordered_task_names {num_embeddings} \
                             Please ensure that the metadata file has the same number of tasks as chosen tasks")
        pretrained_task_embedding_dim = pretrained_embedding.shape[1]
        pretrained_embedding = nn.Embedding.from_pretrained(
            embeddings=pretrained_embedding,
            freeze=True,
        )
        
        projection_layer = nn.Sequential(
            nn.Linear(
                in_features = pretrained_task_embedding_dim, out_features = 2 * pretrained_task_embedding_dim, bias=context_encoder_bias
            ),
            nn.ReLU(),
            nn.Linear(in_features = 2 * pretrained_task_embedding_dim, out_features = pretrained_task_embedding_dim,bias=context_encoder_bias),
            nn.ReLU(),
        )

        self.embedding = nn.Sequential(
            pretrained_embedding,
            nn.ReLU(),
            projection_layer,
        )

        mlp_args['input_size'] = pretrained_task_embedding_dim
        self.mlp = self._build_mlp(**mlp_args)
        
        # Convert existing layers to have no bias if context_encoder_bias is False and initialize weights
        for i,layer in enumerate(self.mlp):
            if isinstance(layer, nn.Linear):
                if not context_encoder_bias:
                    layer.bias = None
                nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('relu'))

    def forward(self, task_indices: torch.Tensor) -> torch.Tensor:
        # Evaluate the 768->1536->768->50->50 encoder on the T unique tasks once per forward pass
        x = self.embedding[0].weight
        x = self.embedding[1](x)
        x = self.embedding[2](x)
        all_contexts = self.mlp(x)
        return all_contexts[task_indices]