import torch
import torch.nn as nn

from rl_games.algos_torch import network_builder


class BaseMTBuilder(network_builder.NetworkBuilder):
    """Minimal rl_games NetworkBuilder shell that delegates construction to `network_cls`."""

    network_cls = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def load(self, params):
        self.params = params

    def build(self, name, **kwargs):
        return self.network_cls(self.params, **kwargs)


class BaseContinuousA2CNetwork(network_builder.NetworkBuilder.BaseNetwork):
    """Shared base for continuous-action multi-task A2C networks.

    Handles common config parsing (`separate`, `space.continuous`, `fixed_sigma`),
    fixed-sigma parameter creation/initialization, default `forward(obs_dict)`,
    and rl_games `BaseNetwork` interface methods.

    Subclasses typically implement `__init__` (calling `super().__init__()`,
    `self.load_common_params(params)`, building `self.actor` / `self.critic`,
    and calling `self._init_continuous_sigma(action_dim)`).
    """

    def __init__(self):
        super().__init__()

    def load_common_params(self, params: dict):
        self.separate = params.get('separate', False)
        self.value_activation = params.get('value_activation', 'None')
        self.normalization = params.get('normalization', None)
        self.central_value = params.get('central_value', False)

        space = params.get('space', {})
        if 'continuous' not in space:
            raise ValueError("Only continuous action spaces are supported by this A2C builder.")
        self.is_continuous = True
        self.is_discrete = False
        self.is_multi_discrete = False
        self.space_config = space['continuous']
        self.fixed_sigma = self.space_config['fixed_sigma']

    def _init_continuous_sigma(self, action_dim: int, head_in_dim: int = None):
        self.sigma_act = self.activations_factory.create(self.space_config['sigma_activation'])
        sigma_init = self.init_factory.create(**self.space_config['sigma_init'])

        if self.fixed_sigma:
            self.sigma = nn.Parameter(
                torch.zeros(action_dim, requires_grad=True, dtype=torch.float32),
                requires_grad=True,
            )
            sigma_init(self.sigma)
        else:
            if head_in_dim is None:
                raise ValueError("head_in_dim is required when fixed_sigma=False.")
            self.sigma = nn.Linear(head_in_dim, action_dim)
            sigma_init(self.sigma.weight)
            if self.sigma.bias is not None:
                nn.init.zeros_(self.sigma.bias)

    def forward(self, obs_dict: dict):
        obs = obs_dict['obs']
        states = obs_dict.get('states', None)

        if self.separate:
            mu = self.actor(obs)
            value = self.critic(obs)
        else:
            mu, value = self.actor(obs)

        if not self.fixed_sigma:
            raise NotImplementedError("Only fixed_sigma=True is supported by default forward().")

        sigma = mu * 0.0 + self.sigma_act(self.sigma)
        return mu, sigma, value, states

    def is_separate_critic(self):
        return self.separate

    def is_rnn(self):
        return False

    def get_default_rnn_state(self):
        return None


class TaskEmbedder(nn.Module):
    """Optionally replaces the trailing one-hot task vector with a learned nn.Embedding."""

    def __init__(
        self,
        learn_task_embedding: bool,
        num_tasks: int,
        task_embedding_dim: int,
        max_norm: float = None,
        device: torch.device = None,
    ):
        super().__init__()
        self.learn_embedding = learn_task_embedding
        self.num_tasks = num_tasks
        if self.learn_embedding:
            self.embedding = nn.Embedding(
                num_tasks,
                task_embedding_dim,
                max_norm=max_norm,
                device=device,
            )
        else:
            self.embedding = None

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.embedding is None:
            return obs
        task_ids_one_hot = obs[..., -self.num_tasks:]
        task_indices = torch.argmax(task_ids_one_hot, dim=-1)
        task_embeds = self.embedding(task_indices)
        x = torch.cat([obs[..., :-self.num_tasks], task_embeds], dim=-1)
        return x


class MultiHeadLinear(nn.Module):
    """Task-indexed multi-head linear layer computed via a single batched matmul (zero CPU syncs)."""

    def __init__(self, num_tasks: int, in_features: int, out_features: int, init_fn=None):
        super().__init__()
        self.num_tasks = num_tasks
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(num_tasks, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(num_tasks, out_features))
        for i in range(num_tasks):
            if init_fn is not None:
                init_fn(self.weight[i])
            else:
                nn.init.xavier_uniform_(self.weight[i], gain=nn.init.calculate_gain('linear'))

    def forward(self, x: torch.Tensor, task_indices: torch.Tensor) -> torch.Tensor:
        w = self.weight[task_indices]
        b = self.bias[task_indices]
        out = torch.bmm(w, x.unsqueeze(-1)).squeeze(-1) + b
        return out

