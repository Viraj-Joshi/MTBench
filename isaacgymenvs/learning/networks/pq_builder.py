from rl_games.algos_torch import network_builder
from isaacgymenvs.learning.networks.pq_network import QNetwork


class PQNBuilder(network_builder.NetworkBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def load(self, params):
        self.params = params

    def build(self, name, **kwargs):
        return PQNBuilder.Network(self.params, **kwargs)

    class Network(network_builder.NetworkBuilder.BaseNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            actions_num = kwargs.pop('actions_num')
            obs_dim = kwargs.pop('obs_dim')
            num_bins_per_dim = kwargs.pop('num_bins_per_dim')
            action_space_type = kwargs.pop('action_space_type')

            q_cfg = params['q']
            output_dim = num_bins_per_dim * actions_num if action_space_type == "multi_discrete" else actions_num

            print("Building Critic")
            self.critic = QNetwork(
                is_residual_network=q_cfg['residual_network'],
                action_space_type=action_space_type,
                num_bins_per_dim=num_bins_per_dim,
                in_features=obs_dim,
                output_dim=output_dim,
                num_blocks=q_cfg['num_blocks'],
                hidden_features=q_cfg['D'],
                norm_input=q_cfg.get('norm_first_layer', False),
            )
