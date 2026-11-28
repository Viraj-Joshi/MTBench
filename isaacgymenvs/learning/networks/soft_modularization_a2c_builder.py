import torch

from isaacgymenvs.learning.networks.base_a2c_builder import BaseContinuousA2CNetwork, BaseMTBuilder
from isaacgymenvs.learning.networks.soft_modularized_network import (
    SharedPPOSoftModularizedMLP,
    SoftModularizedMLPWrapper,
    weight_init,
)


class SoftModularizedA2CBuilder(BaseMTBuilder):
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
            soft_cfg = params['soft_network']
            state_cfg = params['state_encoder']
            task_cfg = params['task_encoder']
            is_d2rl = soft_cfg.get('d2rl', False)

            actor_args = {
                'input_size': true_obs_dim,
                'num_experts': soft_cfg['num_experts'],
                'D': soft_cfg['D'],
                'num_layers': soft_cfg['num_layers'],
                'unique_task_indices': unique_task_indices,
                'fixed_sigma': self.fixed_sigma,
                'd2rl': is_d2rl,
            }
            state_encoder_args = {
                'input_size': true_obs_dim,
                'units': state_cfg['units'],
                'activation': state_cfg['activation'],
                'dense_func': torch.nn.Linear,
                'd2rl': is_d2rl,
            }
            task_encoder_args = {
                'input_size': task_embedding_dim,
                'units': task_cfg['units'],
                'activation': task_cfg['activation'],
                'dense_func': torch.nn.Linear,
                'd2rl': is_d2rl,
            }

            if not self.separate:
                print("Building Shared Actor and Critic")
                self.actor = SharedPPOSoftModularizedMLP(
                    action_dim, self.value_size, task_encoder_args, state_encoder_args, actor_args
                )
                self.actor.apply(weight_init)
            else:
                print("Building Separate Actor")
                self.actor = SoftModularizedMLPWrapper(action_dim, task_encoder_args, state_encoder_args, actor_args)
                self.actor.apply(weight_init)

                print("Building Separate Critic")
                self.critic = SoftModularizedMLPWrapper(
                    self.value_size, task_encoder_args, state_encoder_args, actor_args.copy()
                )
                self.critic.apply(weight_init)

            self._init_continuous_sigma(action_dim, head_in_dim=soft_cfg['D'])

    network_cls = Network
