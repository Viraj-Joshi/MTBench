import math
import torch
import torch.nn as nn

from rl_games.algos_torch import network_builder

from isaacgymenvs.learning.networks.simba_v2 import (
    HyperEmbedder,
    HyperLERPBlock,
    HyperCategoricalValue,
    HyperTanhPolicy,
)
from isaacgymenvs.learning.networks.td3_builder import (
    _compute_c51_projection_weights,
    _apply_c51_projection,
)


def _simba_hyperparams(hidden_dim: int, num_blocks: int):
    return dict(
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        scaler_init=math.sqrt(2.0 / hidden_dim),
        scaler_scale=math.sqrt(2.0 / hidden_dim),
        alpha_init=1.0 / (num_blocks + 1),
        alpha_scale=1.0 / math.sqrt(hidden_dim),
        expansion=4,
        c_shift=3.0,
    )


class FastTD3SimbaV2Builder(network_builder.NetworkBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def load(self, params):
        self.params = params

    def build(self, name, **kwargs):
        return FastTD3SimbaV2Builder.Network(self.params, **kwargs)

    class Network(network_builder.NetworkBuilder.BaseNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            action_dim = kwargs.pop('action_shape')[0]
            obs_shape = kwargs.pop('input_shape')
            num_envs = kwargs.pop('num_envs')
            device = kwargs.pop('device')
            learn_task_embedding = kwargs.pop('learn_task_embedding', False)
            task_indices = kwargs.pop('task_indices', None)
            num_tasks = int(torch.unique(task_indices).shape[0]) if task_indices is not None else 0
            task_embedding_dim = kwargs.pop('task_embedding_dim', 0)

            real_obs_dim = obs_shape[0] - num_tasks
            obs_dim = real_obs_dim + task_embedding_dim if learn_task_embedding else obs_shape[0]

            actor_cfg = params['actor']
            critic_cfg = params['critic']

            print("Building Actor")
            self.actor = Actor(
                n_obs=obs_dim,
                n_act=action_dim,
                num_envs=num_envs,
                learn_task_embedding=learn_task_embedding,
                task_embedding_dim=task_embedding_dim,
                num_tasks=num_tasks,
                std_min=actor_cfg.get('std_min', 0.05),
                std_max=actor_cfg.get('std_max', 0.8),
                device=device,
                **_simba_hyperparams(actor_cfg['hidden_feature'], actor_cfg['num_blocks']),
            )

            critic_kwargs = dict(
                n_obs=obs_dim,
                n_act=action_dim,
                num_atoms=critic_cfg['num_atoms'],
                v_min=critic_cfg['v_min'],
                v_max=critic_cfg['v_max'],
                learn_task_embedding=learn_task_embedding,
                task_embedding_dim=task_embedding_dim,
                num_tasks=num_tasks,
                device=device,
                **_simba_hyperparams(critic_cfg['hidden_feature'], critic_cfg['num_blocks']),
            )
            print("Building Critic")
            self.critic = Critic(**critic_kwargs)
            print("Building Critic Target")
            self.critic_target = Critic(**critic_kwargs)
            self.critic_target.load_state_dict(self.critic.state_dict())


class DistributionalQNetwork(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
        hidden_dim: int,
        scaler_init: float,
        scaler_scale: float,
        alpha_init: float,
        alpha_scale: float,
        num_blocks: int,
        c_shift: float,
        expansion: int,
        device: torch.device = None,
    ):
        super().__init__()
        self.embedder = HyperEmbedder(
            in_dim=n_obs + n_act,
            hidden_dim=hidden_dim,
            scaler_init=scaler_init,
            scaler_scale=scaler_scale,
            c_shift=c_shift,
            device=device,
        )
        self.encoder = nn.Sequential(
            *[
                HyperLERPBlock(
                    hidden_dim=hidden_dim,
                    scaler_init=scaler_init,
                    scaler_scale=scaler_scale,
                    alpha_init=alpha_init,
                    alpha_scale=alpha_scale,
                    expansion=expansion,
                    device=device,
                )
                for _ in range(num_blocks)
            ]
        )
        self.predictor = HyperCategoricalValue(
            hidden_dim=hidden_dim,
            num_bins=num_atoms,
            scaler_init=1.0,
            scaler_scale=1.0,
            device=device,
        )
        self.v_min = v_min
        self.v_max = v_max
        self.num_atoms = num_atoms

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, actions], 1)
        x = self.embedder(x)
        x = self.encoder(x)
        x = self.predictor(x)
        return x

    def projection(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: torch.Tensor,
        q_support: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        l, u, w_l, w_u = _compute_c51_projection_weights(
            rewards, bootstrap, discount, q_support, self.v_min, self.v_max, self.num_atoms
        )
        return _apply_c51_projection(self.forward(obs, actions), l, u, w_l, w_u)


class Critic(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
        hidden_dim: int,
        scaler_init: float,
        scaler_scale: float,
        alpha_init: float,
        alpha_scale: float,
        num_blocks: int,
        c_shift: float,
        expansion: int,
        learn_task_embedding: bool,
        task_embedding_dim: int,
        num_tasks: int,
        device: torch.device = None,
    ):
        super().__init__()
        q_kwargs = dict(
            n_obs=n_obs,
            n_act=n_act,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=hidden_dim,
            scaler_init=scaler_init,
            scaler_scale=scaler_scale,
            alpha_init=alpha_init,
            alpha_scale=alpha_scale,
            num_blocks=num_blocks,
            c_shift=c_shift,
            expansion=expansion,
            device=device,
        )
        self.qnet1 = DistributionalQNetwork(**q_kwargs)
        self.qnet2 = DistributionalQNetwork(**q_kwargs)

        self.task_embedding = torch.nn.Embedding(
            num_embeddings=num_tasks,
            embedding_dim=task_embedding_dim,
            max_norm=1.0,
            device=device,
        ) if (learn_task_embedding and num_tasks > 0) else None

        self.register_buffer(
            "q_support", torch.linspace(v_min, v_max, num_atoms, device=device)
        )
        self.num_tasks = num_tasks
        self.v_min = v_min
        self.v_max = v_max
        self.num_atoms = num_atoms
        self.device = device

    def _embed_obs(self, obs: torch.Tensor, task_indices: torch.Tensor = None) -> torch.Tensor:
        if self.task_embedding is not None:
            if task_indices is None:
                task_indices = torch.argmax(obs[..., -self.num_tasks:], dim=1)
            task_embeddings = self.task_embedding(task_indices)
            obs = torch.cat([obs[..., :-self.num_tasks], task_embeddings], dim=-1)
        return obs

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor, task_indices: torch.Tensor = None
    ):
        obs = self._embed_obs(obs, task_indices)
        return self.qnet1(obs, actions), self.qnet2(obs, actions)

    def projection(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: torch.Tensor,
        task_indices: torch.Tensor = None,
    ):
        obs = self._embed_obs(obs, task_indices)
        l, u, w_l, w_u = _compute_c51_projection_weights(
            rewards, bootstrap, discount, self.q_support, self.v_min, self.v_max, self.num_atoms
        )
        q1_proj = _apply_c51_projection(self.qnet1(obs, actions), l, u, w_l, w_u)
        q2_proj = _apply_c51_projection(self.qnet2(obs, actions), l, u, w_l, w_u)
        return q1_proj, q2_proj

    def get_value(self, probs: torch.Tensor) -> torch.Tensor:
        return torch.sum(probs * self.q_support, dim=1)


class Actor(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        hidden_dim: int,
        num_blocks: int,
        scaler_init: float,
        scaler_scale: float,
        alpha_init: float,
        alpha_scale: float,
        expansion: int,
        c_shift: float,
        learn_task_embedding: bool,
        num_tasks: int,
        task_embedding_dim: int,
        std_min: float = 0.05,
        std_max: float = 0.8,
        device: torch.device = None,
    ):
        super().__init__()
        self.n_act = n_act
        self.n_envs = num_envs
        self.num_tasks = num_tasks
        self.device = device

        self.embedder = HyperEmbedder(
            in_dim=n_obs,
            hidden_dim=hidden_dim,
            scaler_init=scaler_init,
            scaler_scale=scaler_scale,
            c_shift=c_shift,
            device=device,
        )
        self.encoder = nn.Sequential(
            *[
                HyperLERPBlock(
                    hidden_dim=hidden_dim,
                    scaler_init=scaler_init,
                    scaler_scale=scaler_scale,
                    alpha_init=alpha_init,
                    alpha_scale=alpha_scale,
                    expansion=expansion,
                    device=device,
                )
                for _ in range(num_blocks)
            ]
        )
        self.predictor = HyperTanhPolicy(
            hidden_dim=hidden_dim,
            action_dim=n_act,
            scaler_init=1.0,
            scaler_scale=1.0,
            device=device,
        )

        self.task_embedding = torch.nn.Embedding(
            num_embeddings=num_tasks,
            embedding_dim=task_embedding_dim,
            max_norm=1.0,
            device=device,
        ) if (learn_task_embedding and num_tasks > 0) else None

        self.register_buffer(
            "noise_scales",
            torch.rand(num_envs, 1, device=device) * (std_max - std_min) + std_min,
        )
        self.register_buffer("std_min", torch.as_tensor(std_min, device=device))
        self.register_buffer("std_max", torch.as_tensor(std_max, device=device))

    def forward(self, obs: torch.Tensor, task_indices: torch.Tensor = None) -> torch.Tensor:
        if self.task_embedding is not None:
            if task_indices is None:
                task_indices = torch.argmax(obs[..., -self.num_tasks:], dim=1)
            task_embeddings = self.task_embedding(task_indices)
            obs = torch.cat([obs[..., :-self.num_tasks], task_embeddings], dim=-1)
        x = self.embedder(obs)
        x = self.encoder(x)
        action = self.predictor(x)
        return action

    def explore(
        self,
        obs: torch.Tensor,
        dones: torch.Tensor = None,
        deterministic: bool = False,
        task_indices: torch.Tensor = None,
    ) -> torch.Tensor:
        if dones is not None:
            new_scales = (
                torch.rand(self.n_envs, 1, device=obs.device)
                * (self.std_max - self.std_min)
                + self.std_min
            )
            self.noise_scales.copy_(torch.where(dones.view(-1, 1) > 0, new_scales, self.noise_scales))

        act = self(obs, task_indices)
        if deterministic:
            return act
        return act + torch.randn_like(act) * self.noise_scales
