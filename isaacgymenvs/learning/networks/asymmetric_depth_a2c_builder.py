import torch
from torch import nn

from isaacgymenvs.learning.networks.base_a2c_builder import (
    BaseContinuousA2CNetwork,
    BaseMTBuilder,
    TaskEmbedder,
)


class AsymmetricDepthA2CBuilder(BaseMTBuilder):
    class Network(BaseContinuousA2CNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            self.actions_num = kwargs.pop('actions_num')
            input_shape = kwargs.pop('input_shape')
            self.value_size = kwargs.pop('value_size', 1)
            self.num_seqs = kwargs.pop('num_seqs', 1)

            learn_task_embedding = kwargs.pop('learn_task_embedding', False)
            num_tasks = torch.unique(kwargs['task_indices']).shape[0]
            task_embedding_dim = kwargs.pop('task_embedding_dim')
            real_obs_dim = input_shape[0] - num_tasks
            obs_dim = real_obs_dim + task_embedding_dim if learn_task_embedding else input_shape[0]

            self.load_common_params(params)
            if not self.separate:
                raise NotImplementedError("AsymmetricDepthA2CBuilder only supports separate actor and critic networks.")

            actor_cfg = params['actor']
            critic_cfg = params['critic']
            actor_units = actor_cfg['units']
            critic_width = critic_cfg['critic_width']
            critic_blocks = critic_cfg['critic_blocks']

            actor_out_size = actor_units[-1] if len(actor_units) > 0 else obs_dim

            actor_mlp = self._build_mlp(
                input_size=obs_dim,
                units=actor_units,
                activation=actor_cfg['activation'],
                norm_func_name=actor_cfg.get('normalization', None),
                dense_func=nn.Linear,
                d2rl=actor_cfg.get('d2rl', False),
                norm_only_first_layer=actor_cfg.get('norm_only_first_layer', False),
            )
            mu_act = self.activations_factory.create(self.space_config['mu_activation'])
            self.actor = Actor(
                actor_mlp=actor_mlp,
                actor_out_size=actor_out_size,
                actions_num=self.actions_num,
                mu_act=mu_act,
                learn_task_embedding=learn_task_embedding,
                num_tasks=num_tasks,
                task_embedding_dim=task_embedding_dim,
            )

            value_layer = self._build_value_layer(critic_width, self.value_size)
            value_act = self.activations_factory.create(critic_cfg.get('value_activation', 'None'))
            self.critic = Critic(
                input_size=obs_dim,
                width=critic_width,
                num_blocks=critic_blocks,
                value_layer=value_layer,
                value_act=value_act,
                learn_task_embedding=learn_task_embedding,
                num_tasks=num_tasks,
                task_embedding_dim=task_embedding_dim,
            )

            self._init_continuous_sigma(self.actions_num, head_in_dim=actor_out_size)
            self._init_weights(actor_cfg['initializer'], critic_cfg['initializer'])

        def _init_weights(self, actor_initializer: dict, critic_initializer: dict):
            mu_init = self.init_factory.create(**self.space_config['mu_init'])
            actor_init = self.init_factory.create(**actor_initializer)
            critic_init = self.init_factory.create(**critic_initializer)

            for m in self.actor.actor_mlp.modules():
                if isinstance(m, nn.Linear):
                    actor_init(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

            mu_init(self.actor.mu.weight)
            if self.actor.mu.bias is not None:
                nn.init.zeros_(self.actor.mu.bias)

            for m in self.critic.modules():
                if isinstance(m, nn.Linear):
                    critic_init(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    network_cls = Network


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        layers = []
        for _ in range(4):
            layers.append(nn.Linear(width, width))
            layers.append(nn.LayerNorm(width))
            layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        out = out + x
        return out


class Actor(nn.Module):
    def __init__(
        self,
        actor_mlp: nn.Module,
        actor_out_size: int,
        actions_num: int,
        mu_act: nn.Module,
        learn_task_embedding: bool,
        num_tasks: int,
        task_embedding_dim: int,
    ):
        super().__init__()
        self.embedder = TaskEmbedder(learn_task_embedding, num_tasks, task_embedding_dim)
        self.actor_mlp = actor_mlp
        self.mu = nn.Linear(actor_out_size, actions_num)
        self.mu_act = mu_act

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.embedder(obs)
        x = self.actor_mlp(x)
        mu = self.mu_act(self.mu(x))
        return mu


class Critic(nn.Module):
    def __init__(
        self,
        input_size: int,
        width: int,
        num_blocks: int,
        value_layer: nn.Module,
        value_act: nn.Module,
        learn_task_embedding: bool,
        num_tasks: int,
        task_embedding_dim: int,
    ):
        super().__init__()
        self.embedder = TaskEmbedder(learn_task_embedding, num_tasks, task_embedding_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(width) for _ in range(num_blocks)])
        self.value = value_layer
        self.value_act = value_act

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.embedder(obs)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        value = self.value_act(self.value(x))
        return value
