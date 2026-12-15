import torch
import torch.nn as nn

from isaacgymenvs.learning.networks.base_a2c_builder import (
    BaseContinuousA2CNetwork,
    BaseMTBuilder,
    TaskEmbedder,
)


class BROA2CBuilder(BaseMTBuilder):
    class Network(BaseContinuousA2CNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            action_dim = kwargs.pop('actions_num')
            obs_shape = kwargs.pop('input_shape')
            device = kwargs.pop('device')
            learn_task_embedding = kwargs.pop('learn_task_embedding', False)
            num_tasks = torch.unique(kwargs['task_indices']).shape[0]
            task_embedding_dim = kwargs.pop('task_embedding_dim')
            real_obs_dim = obs_shape[0] - num_tasks
            obs_dim = real_obs_dim + task_embedding_dim if learn_task_embedding else obs_shape[0]

            self.load_common_params(params)
            if not self.separate:
                raise NotImplementedError("BRO + PPO only supports separate actor and critic networks for now.")

            actor_cfg = params['actor']
            critic_cfg = params['critic']
            if 'dv' in critic_cfg:
                raise NotImplementedError("Distributional critic is not implemented for BRO.")

            print("Building Actor")
            self.actor = Actor(
                n_obs=obs_dim,
                n_act=action_dim,
                hidden_dim=actor_cfg['hidden_dim'],
                num_blocks=actor_cfg['num_blocks'],
                learn_task_embedding=learn_task_embedding,
                num_tasks=num_tasks,
                task_embedding_dim=task_embedding_dim,
                device=device,
            )

            print("Building Critic")
            self.critic = Critic(
                n_obs=obs_dim,
                hidden_dim=critic_cfg['hidden_dim'],
                num_blocks=critic_cfg['num_blocks'],
                learn_task_embedding=learn_task_embedding,
                num_tasks=num_tasks,
                task_embedding_dim=task_embedding_dim,
                device=device,
            )

            self._init_continuous_sigma(action_dim, head_in_dim=actor_cfg['hidden_dim'])

    network_cls = Network


class Critic(nn.Module):
    def __init__(
        self,
        n_obs: int,
        hidden_dim: int,
        num_blocks: int,
        learn_task_embedding: bool,
        num_tasks: int,
        task_embedding_dim: int,
        device: torch.device = None,
    ):
        super().__init__()
        self.task_embedder = TaskEmbedder(
            learn_task_embedding=learn_task_embedding,
            num_tasks=num_tasks,
            task_embedding_dim=task_embedding_dim,
            max_norm=1.0,
            device=device,
        )

        embedder = nn.Sequential(
            nn.Linear(n_obs, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        encoder = nn.Sequential(
            *[
                BRONetBlock(in_dim=hidden_dim, hidden_dim=hidden_dim)
                for _ in range(num_blocks)
            ]
        )
        predictor = nn.Linear(hidden_dim, 1)

        self.critic = nn.Sequential(
            embedder,
            encoder,
            predictor,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.task_embedder(obs)
        x = self.critic(x)
        return x


class Actor(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden_dim: int,
        num_blocks: int,
        learn_task_embedding: bool,
        num_tasks: int,
        task_embedding_dim: int,
        device: torch.device = None,
    ):
        super().__init__()
        self.n_act = n_act
        self.task_embedder = TaskEmbedder(
            learn_task_embedding=learn_task_embedding,
            num_tasks=num_tasks,
            task_embedding_dim=task_embedding_dim,
            max_norm=1.0,
            device=device,
        )

        self.embedder = nn.Sequential(
            nn.Linear(n_obs, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.encoder = nn.Sequential(
            *[
                BRONetBlock(in_dim=hidden_dim, hidden_dim=hidden_dim)
                for _ in range(num_blocks)
            ]
        )
        self.predictor = nn.Linear(hidden_dim, n_act)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.task_embedder(obs)
        x = self.embedder(x)
        x = self.encoder(x)
        x = self.predictor(x)
        return x


class BRONetBlock(nn.Module):
    """A residual block following BRO."""

    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_dim),
            nn.LayerNorm(in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out

