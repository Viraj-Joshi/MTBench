import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from isaacgymenvs.learning.networks.simba_v2 import (
    HyperEmbedder,
    HyperLERPBlock,
    HyperPolicy,
    HyperCategoricalValue,
)
from isaacgymenvs.learning.networks.base_a2c_builder import (
    BaseContinuousA2CNetwork,
    BaseMTBuilder,
    TaskEmbedder,
)


class SimbaV2A2CBuilder(BaseMTBuilder):
    class Network(BaseContinuousA2CNetwork):
        def __init__(self, params, **kwargs):
            super().__init__()
            action_dim = kwargs.pop('actions_num')
            obs_shape = kwargs.pop('input_shape')
            num_envs = kwargs['task_indices'].shape[0]
            device = kwargs.pop('device')
            learn_task_embedding = kwargs.pop('learn_task_embedding', False)
            num_tasks = torch.unique(kwargs['task_indices']).shape[0]
            task_embedding_dim = kwargs.pop('task_embedding_dim')
            real_obs_dim = obs_shape[0] - num_tasks
            obs_dim = real_obs_dim + task_embedding_dim if learn_task_embedding else obs_shape[0]

            self.load_common_params(params)
            if not self.separate:
                raise NotImplementedError("SimbaV2 + PPO only supports separate actor and critic networks for now.")

            a_dim = params['actor']['hidden_dim']
            a_blocks = params['actor']['num_blocks']
            c_dim = params['critic']['hidden_dim']
            c_blocks = params['critic']['num_blocks']
            dv = None
            if 'dv' in params['critic']:
                dv = {
                    'v_min': params['critic']['dv']['v_min'],
                    'v_max': params['critic']['dv']['v_max'],
                    'num_atoms': params['critic']['dv']['num_atoms'],
                }

            print("Building Actor")
            self.actor = Actor(
                n_obs=obs_dim,
                n_act=action_dim,
                num_envs=num_envs,
                hidden_dim=a_dim,
                scaler_init=math.sqrt(2.0 / a_dim),
                scaler_scale=math.sqrt(2.0 / a_dim),
                alpha_init=1.0 / (a_blocks + 1),
                alpha_scale=1.0 / math.sqrt(a_dim),
                expansion=4,
                c_shift=3.0,
                num_blocks=a_blocks,
                learn_task_embedding=learn_task_embedding,
                num_tasks=num_tasks,
                task_embedding_dim=task_embedding_dim,
                device=device,
            )

            print("Building Critic")
            self.critic = Critic(
                n_obs=obs_dim,
                n_act=action_dim,
                dv=dv,
                hidden_dim=c_dim,
                scaler_init=math.sqrt(2.0 / c_dim),
                scaler_scale=math.sqrt(2.0 / c_dim),
                alpha_init=1.0 / (c_blocks + 1),
                alpha_scale=1.0 / math.sqrt(c_dim),
                expansion=4,
                c_shift=3.0,
                num_blocks=c_blocks,
                learn_task_embedding=learn_task_embedding,
                num_tasks=num_tasks,
                task_embedding_dim=task_embedding_dim,
                device=device,
            )

            self._init_continuous_sigma(action_dim, head_in_dim=a_dim)

    network_cls = Network

class DistributionalVNetwork(nn.Module):
    def __init__(
        self,
        n_obs: int,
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

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs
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
        discount: float,
        q_support: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        delta_z = (self.v_max - self.v_min) / (self.num_atoms - 1)
        batch_size = rewards.shape[0]

        target_z = (
            rewards.unsqueeze(1)
            + bootstrap.unsqueeze(1) * discount.unsqueeze(1) * q_support
        )
        target_z = target_z.clamp(self.v_min, self.v_max)
        b = (target_z - self.v_min) / delta_z
        l = torch.floor(b).long()
        u = torch.ceil(b).long()

        l_mask = torch.logical_and((u > 0), (l == u))
        u_mask = torch.logical_and((l < (self.num_atoms - 1)), (l == u))

        l = torch.where(l_mask, l - 1, l)
        u = torch.where(u_mask, u + 1, u)

        next_dist = F.softmax(self.forward(obs, actions), dim=1)
        proj_dist = torch.zeros_like(next_dist)
        offset = (
            torch.linspace(
                0, (batch_size - 1) * self.num_atoms, batch_size, device=device
            )
            .unsqueeze(1)
            .expand(batch_size, self.num_atoms)
            .long()
        )
        proj_dist.view(-1).index_add_(
            0, (l + offset).view(-1), (next_dist * (u.float() - b)).view(-1)
        )
        proj_dist.view(-1).index_add_(
            0, (u + offset).view(-1), (next_dist * (b - l.float())).view(-1)
        )
        return proj_dist

class Critic(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        dv: dict,
        hidden_dim: int,
        scaler_init: float,
        scaler_scale: float,
        alpha_init: float,
        alpha_scale: float,
        num_blocks: int,
        c_shift: float,
        expansion: int,
        learn_task_embedding: bool,
        num_tasks: int,
        task_embedding_dim: int,
        device: torch.device = None,
    ):
        super().__init__()
        self.is_distributional = dv is not None

        if self.is_distributional:
            v_min = dv['v_min']
            v_max = dv['v_max']
            num_atoms = dv['num_atoms']
            self.critic = DistributionalVNetwork(
                n_obs=n_obs,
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

            self.register_buffer(
            "q_support", torch.linspace(v_min, v_max, num_atoms, device=device)
            )
            self.device = device
        else:
            self.critic = nn.Sequential(
                HyperEmbedder(
                    in_dim=n_obs,
                    hidden_dim=hidden_dim,
                    scaler_init=scaler_init,
                    scaler_scale=scaler_scale,
                    c_shift=c_shift,
                    device=device,
                ),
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
                ],
                HyperPolicy(
                    hidden_dim=hidden_dim,
                    action_dim=1,
                    scaler_init=1.0,
                    scaler_scale=1.0,
                    device=device,
                )
            )
        
        self.task_embedder = TaskEmbedder(
            learn_task_embedding=learn_task_embedding,
            num_tasks=num_tasks,
            task_embedding_dim=task_embedding_dim,
            max_norm=1.0,
            device=device,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.task_embedder(obs)
        x = self.critic(x)
        return x

    def projection(
        self,
        obs: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: float,
    ) -> torch.Tensor:
        """Projection operation that includes q_support directly"""
        if not self.is_distributional:
            raise ValueError("Critic is not distributional, cannot project.")
        q1_proj = self.critic.projection(
            obs,
            rewards,
            bootstrap,
            discount,
            self.q_support,
            self.q_support.device,
        )
        
        return q1_proj

    def get_value(self, probs: torch.Tensor) -> torch.Tensor:
        """Calculate value from logits using support"""
        if not self.is_distributional:
            raise ValueError("Critic is not distributional, cannot get value.")
        return torch.sum(probs * self.q_support, dim=1)


class Actor(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        hidden_dim: int,
        scaler_init: float,
        scaler_scale: float,
        alpha_init: float,
        alpha_scale: float,
        expansion: int,
        c_shift: float,
        num_blocks: int,
        learn_task_embedding: bool,
        num_tasks: int,
        task_embedding_dim: int,
        device: torch.device = None,
    ):
        super().__init__()
        self.n_act = n_act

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
        self.predictor = HyperPolicy(
            hidden_dim=hidden_dim,
            action_dim=n_act,
            scaler_init=1.0,
            scaler_scale=1.0,
            device=device,
        )

        self.task_embedder = TaskEmbedder(
            learn_task_embedding=learn_task_embedding,
            num_tasks=num_tasks,
            task_embedding_dim=task_embedding_dim,
            max_norm=1.0,
            device=device,
        )
        self.n_envs = num_envs
        self.device = device

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.task_embedder(obs)
        x = self.embedder(x)
        x = self.encoder(x)
        x = self.predictor(x)
        return x

