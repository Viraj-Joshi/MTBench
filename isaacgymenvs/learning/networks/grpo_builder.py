import torch
from torch import nn

from isaacgymenvs.learning.networks.base_a2c_builder import BaseContinuousA2CNetwork, BaseMTBuilder


class GRPOBuilder(BaseMTBuilder):
    class Network(BaseContinuousA2CNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            actions_num = kwargs.pop('actions_num')
            input_shape = kwargs.pop('input_shape')
            self.num_seqs = kwargs.pop('num_seqs', 1)

            self.load_common_params(params)
            mlp_cfg = params['mlp']
            units = mlp_cfg['units']

            self.actor_mlp = self._build_mlp(
                input_size=input_shape[0],
                units=units,
                activation=mlp_cfg['activation'],
                norm_func_name=self.normalization,
                dense_func=nn.Linear,
                d2rl=mlp_cfg.get('d2rl', False),
                norm_only_first_layer=mlp_cfg.get('norm_only_first_layer', False),
            )

            out_size = units[-1] if len(units) > 0 else input_shape[0]
            self.mu = nn.Linear(out_size, actions_num)
            self.mu_act = self.activations_factory.create(self.space_config['mu_activation'])
            self._init_continuous_sigma(actions_num, head_in_dim=out_size)

            mlp_init = self.init_factory.create(**mlp_cfg['initializer'])
            for m in self.actor_mlp.modules():
                if isinstance(m, nn.Linear):
                    mlp_init(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

            mu_init = self.init_factory.create(**self.space_config['mu_init'])
            mu_init(self.mu.weight)
            if self.mu.bias is not None:
                nn.init.zeros_(self.mu.bias)

        def forward(self, obs_dict: dict):
            obs = obs_dict['obs']
            states = obs_dict.get('rnn_states', None)

            out = self.actor_mlp(obs)
            mu = self.mu_act(self.mu(out))
            if self.fixed_sigma:
                sigma = mu * 0.0 + self.sigma_act(self.sigma)
            else:
                sigma = self.sigma_act(self.sigma(out))
            return mu, sigma, states

        def is_separate_critic(self):
            return True

    network_cls = Network
