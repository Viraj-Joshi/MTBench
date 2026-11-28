import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_games.algos_torch import network_builder


def _compute_c51_projection_weights(
    rewards: torch.Tensor,
    bootstrap: torch.Tensor,
    discount: torch.Tensor,
    q_support: torch.Tensor,
    v_min: float,
    v_max: float,
    num_atoms: int,
):
    """Compute shared C51 categorical projection bin indices and interpolation weights once."""
    delta_z = (v_max - v_min) / (num_atoms - 1)
    target_z = (
        rewards.unsqueeze(1)
        + bootstrap.unsqueeze(1) * discount.unsqueeze(1) * q_support
    ).clamp(v_min, v_max)
    b = (target_z - v_min) / delta_z
    l = torch.floor(b).long()
    u = torch.ceil(b).long()

    eq = l == u
    l_mask = (u > 0) & eq
    u_mask = (l < (num_atoms - 1)) & eq
    l = torch.where(l_mask, l - 1, l)
    u = torch.where(u_mask, u + 1, u)
    return l, u, u.float() - b, b - l.float()


def _apply_c51_projection(
    logits: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    w_l: torch.Tensor,
    w_u: torch.Tensor,
) -> torch.Tensor:
    """Project softmax(logits) onto the fixed C51 support using 2D scatter_add_."""
    next_dist = F.softmax(logits, dim=1)
    proj_dist = torch.zeros_like(next_dist)
    proj_dist.scatter_add_(1, l, next_dist * w_l.to(next_dist.dtype))
    proj_dist.scatter_add_(1, u, next_dist * w_u.to(next_dist.dtype))
    return proj_dist


class FastTD3Builder(network_builder.NetworkBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def load(self, params):
        self.params = params

    def build(self, name, **kwargs):
        return FastTD3Builder.Network(self.params, **kwargs)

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
                init_scale=actor_cfg['init_scale'],
                hidden_dim=actor_cfg['hidden_feature'],
                learn_task_embedding=learn_task_embedding,
                task_embedding_dim=task_embedding_dim,
                num_tasks=num_tasks,
                std_min=actor_cfg.get('std_min', 0.05),
                std_max=actor_cfg.get('std_max', 0.8),
                device=device,
            )

            critic_kwargs = dict(
                n_obs=obs_dim,
                n_act=action_dim,
                num_atoms=critic_cfg['num_atoms'],
                v_min=critic_cfg['v_min'],
                v_max=critic_cfg['v_max'],
                hidden_dim=critic_cfg['hidden_feature'],
                learn_task_embedding=learn_task_embedding,
                task_embedding_dim=task_embedding_dim,
                num_tasks=num_tasks,
                device=device,
            )
            print("Building Critic")
            self.critic = Critic(**critic_kwargs)
            print("Building Critic Target")
            self.critic_target = Critic(**critic_kwargs)
            self.critic_target.load_state_dict(self.critic.state_dict())


# adapted from https://github.com/younggyoseo/FastTD3/blob/main/fast_td3/fast_td3.py

class DistributionalQNetwork(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
        hidden_dim: int,
        device: torch.device = None,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs + n_act, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_atoms, device=device),
        )
        self.v_min = v_min
        self.v_max = v_max
        self.num_atoms = num_atoms

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, actions], 1)
        x = self.net(x)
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
            device=device,
        )
        self.qnet1 = DistributionalQNetwork(**q_kwargs)
        self.qnet2 = DistributionalQNetwork(**q_kwargs)

        self.register_buffer(
            "q_support", torch.linspace(v_min, v_max, num_atoms, device=device)
        )
        self.task_embedding = torch.nn.Embedding(
            num_embeddings=num_tasks,
            embedding_dim=task_embedding_dim,
            max_norm=1.0,
            device=device,
        ) if (learn_task_embedding and num_tasks > 0) else None

        self.num_tasks = num_tasks
        self.v_min = v_min
        self.v_max = v_max
        self.num_atoms = num_atoms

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
        init_scale: float,
        hidden_dim: int,
        learn_task_embedding: bool,
        task_embedding_dim: int,
        num_tasks: int,
        std_min: float = 0.05,
        std_max: float = 0.8,
        device: torch.device = None,
    ):
        super().__init__()
        self.n_act = n_act
        self.n_envs = num_envs
        self.num_tasks = num_tasks

        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.ReLU(),
        )
        self.fc_mu = nn.Sequential(
            nn.Linear(hidden_dim // 4, n_act, device=device),
            nn.Tanh(),
        )
        nn.init.normal_(self.fc_mu[0].weight, 0.0, init_scale)
        nn.init.constant_(self.fc_mu[0].bias, 0.0)

        self.register_buffer(
            "noise_scales",
            torch.rand(num_envs, 1, device=device) * (std_max - std_min) + std_min,
        )
        self.register_buffer("std_min", torch.as_tensor(std_min, device=device))
        self.register_buffer("std_max", torch.as_tensor(std_max, device=device))

        self.task_embedding = torch.nn.Embedding(
            num_embeddings=num_tasks,
            embedding_dim=task_embedding_dim,
            max_norm=1.0,
            device=device,
        ) if (learn_task_embedding and num_tasks > 0) else None

    def forward(self, obs: torch.Tensor, task_indices: torch.Tensor = None) -> torch.Tensor:
        if self.task_embedding is not None:
            if task_indices is None:
                task_indices = torch.argmax(obs[..., -self.num_tasks:], dim=1)
            task_embeddings = self.task_embedding(task_indices)
            obs = torch.cat([obs[..., :-self.num_tasks], task_embeddings], dim=-1)
        x = self.net(obs)
        action = self.fc_mu(x)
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
