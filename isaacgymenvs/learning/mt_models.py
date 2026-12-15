import torch
from torch import nn
import numpy as np

from collections import defaultdict

from rl_games.algos_torch.models import ModelA2CContinuousLogStd, ModelSACContinuous, BaseModel
from rl_games.algos_torch.running_mean_std import RunningMeanStd, RunningMeanStdObs
from rl_games.algos_torch.sac_helper import SquashedNormal
import rl_games.common.divergence as divergence
from rl_games.algos_torch.models import BaseModelNetwork

""" class MTRunningMeanStd(nn.Module):
    def __init__(self, insize, epsilon=1e-05, per_channel=False, norm_only=False):
        self.kwargs = {'insize': insize, 'epsilon': epsilon, 'per_channel': per_channel, 'norm_only': norm_only}

    def forward(self, input, task_id, denorm=False, mask=None): """

class _BatchedRMSView:
    """Compatibility proxy so legacy code indexing `rms[k].eval()` / `rms[k](x)` still works."""
    def __init__(self, parent, tid: int):
        self._parent = parent
        self._tid = int(tid)

    def train(self, mode: bool = True):
        self._parent.train(mode)
        return self

    def eval(self):
        return self.train(False)

    @property
    def running_mean(self):
        return self._parent.running_mean[self._tid]

    @property
    def running_var(self):
        return self._parent.running_var[self._tid]

    @property
    def count(self):
        return self._parent.count[self._tid]

    def __call__(self, x: torch.Tensor, denorm: bool = False):
        tids = torch.full((x.shape[0],), self._tid, dtype=torch.long, device=x.device)
        return self._parent(x, tids, denorm=denorm)


class BatchedRunningMeanStd(nn.Module):
    """Vectorized per-task RunningMeanStd with zero Python loops and zero GPU-CPU syncs."""
    def __init__(self, num_tasks: int, insize, epsilon: float = 1e-5):
        super().__init__()
        self.num_tasks = int(num_tasks)
        self.insize = (insize,) if isinstance(insize, int) else tuple(insize)
        self.dim = int(self.insize[0])
        self.epsilon = float(epsilon)
        self.register_buffer("running_mean", torch.zeros((self.num_tasks, self.dim), dtype=torch.float64))
        self.register_buffer("running_var", torch.ones((self.num_tasks, self.dim), dtype=torch.float64))
        self.register_buffer("count", torch.ones((self.num_tasks,), dtype=torch.float64))

    def __len__(self):
        return self.num_tasks

    def __getitem__(self, idx: int):
        return _BatchedRMSView(self, idx)

    @torch.no_grad()
    def update(self, x: torch.Tensor, task_ids: torch.Tensor):
        tids = task_ids.to(torch.long).view(-1)
        x64 = x.reshape(tids.shape[0], self.dim).to(torch.float64)
        T, D = self.num_tasks, self.dim

        batch_count = torch.zeros(T, dtype=torch.float64, device=x.device)
        batch_count.scatter_add_(0, tids, torch.ones(tids.shape[0], dtype=torch.float64, device=x.device))

        tids_exp = tids.unsqueeze(1).expand(-1, D)
        batch_sum = torch.zeros((T, D), dtype=torch.float64, device=x.device)
        batch_sum.scatter_add_(0, tids_exp, x64)

        safe_bc = batch_count.clamp(min=1.0).unsqueeze(1)
        batch_mean = batch_sum / safe_bc

        centered = x64 - batch_mean[tids]
        batch_m2 = torch.zeros((T, D), dtype=torch.float64, device=x.device)
        batch_m2.scatter_add_(0, tids_exp, centered * centered)
        batch_var = batch_m2 / safe_bc

        bc = batch_count.unsqueeze(1)
        c = self.count.unsqueeze(1)
        tot = c + bc
        delta = batch_mean - self.running_mean
        new_mean = self.running_mean + delta * bc / tot
        new_var = (self.running_var * c + batch_var * bc + (delta * delta) * c * bc / tot) / tot

        has_data = batch_count > 0
        has_data_2d = has_data.unsqueeze(1)
        self.running_mean.copy_(torch.where(has_data_2d, new_mean, self.running_mean))
        self.running_var.copy_(torch.where(has_data_2d, new_var, self.running_var))
        self.count.copy_(torch.where(has_data, self.count + batch_count, self.count))

    @torch.no_grad()
    def forward(self, x: torch.Tensor, task_ids: torch.Tensor, denorm: bool = False):
        tids = task_ids.to(torch.long).view(-1)
        if self.training and not denorm:
            self.update(x, tids)
        mean = self.running_mean[tids].float()
        var = self.running_var[tids].float()
        if denorm:
            y = torch.clamp(x, min=-5.0, max=5.0)
            return torch.sqrt(var + self.epsilon) * y + mean
        y = (x - mean) / torch.sqrt(var + self.epsilon)
        return torch.clamp(y, min=-5.0, max=5.0)


class MTModelNetwork(nn.Module):
    def __init__(self, obs_shape, normalize_value, normalize_input, value_size, task_embedding_dim, num_policies=0):
        nn.Module.__init__(self)

        obs_dim = obs_shape[0]  # true obs dim + task embedding dim (+ policy one-hot for SAPG)
        self.normalize_value = normalize_value
        self.normalize_input = normalize_input
        self.value_size = value_size
        self.task_embedding_dim = task_embedding_dim
        self.num_policies = num_policies

        self.true_obs_dim = obs_dim - self.task_embedding_dim - self.num_policies
        if normalize_value:
            self.value_mean_stds = BatchedRunningMeanStd(task_embedding_dim, (self.value_size,))
        if normalize_input:
            if isinstance(obs_shape, dict):
                self.running_mean_stds = nn.ModuleList([RunningMeanStdObs(self.true_obs_dim) for _ in range(task_embedding_dim)])
            else:
                self.running_mean_stds = BatchedRunningMeanStd(task_embedding_dim, self.true_obs_dim)

    def norm_obs(self, observation, task_indices, norm_task_indices=None, update: bool = True):
        if observation.shape[0] != task_indices.shape[0]:
            raise ValueError(f"number of observations {observation.shape[0]} does not match number of task indices {task_indices.shape[0]}")

        task_indices = task_indices.squeeze(-1).to(torch.long)
        if norm_task_indices is None:
            norm_task_indices = task_indices
        norm_task_indices = norm_task_indices.view(-1).to(torch.long)

        one_hot_tasks = torch.nn.functional.one_hot(task_indices, num_classes=self.task_embedding_dim).float() # (B, num_tasks)

        # Layout: [real_obs (true_obs_dim) | task_oh (task_embedding_dim) | policy_oh (num_policies)]
        true_obs = observation[:, :self.true_obs_dim]
        policy_oh = observation[:, self.true_obs_dim + self.task_embedding_dim:]

        if self.normalize_input:
            with torch.no_grad():
                if update and self.running_mean_stds.training:
                    self.running_mean_stds.update(true_obs, norm_task_indices)
                current_mean = self.running_mean_stds.running_mean[norm_task_indices].float()
                current_var = self.running_mean_stds.running_var[norm_task_indices].float()
                normalized_obs = (true_obs - current_mean) / (current_var + 1e-8).sqrt()
                return torch.cat([normalized_obs, one_hot_tasks, policy_oh], dim=1)
        else:
            return torch.cat([true_obs, one_hot_tasks, policy_oh], dim=1)

    def denorm_value(self, value, task_indices):
        with torch.no_grad():
            if self.normalize_value:
                return self.value_mean_stds(value, task_indices, denorm=True)
            else:
                return value

# taken from FastTD3: https://github.com/younggyoseo/FastTD3
# need per-task normalization for the rewards for distributional critic
class PerTaskEmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values for each task."""

    def __init__(
        self,
        num_tasks: int,
        shape: tuple,
        device: torch.device,
        eps: float = 1e-2,
        until: int = None,
    ):
        """
        Initialize PerTaskEmpiricalNormalization module.

        Args:
            num_tasks (int): The total number of tasks.
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            until (int or None): If specified, learns until the sum of batch sizes
                                 for a specific task exceeds this value.
        """
        super().__init__()
        if not isinstance(shape, tuple):
            shape = (shape,)
        self.num_tasks = num_tasks
        self.shape = shape
        self.eps = eps
        self.until = until
        self.device = device

        # Buffers now have a leading dimension for tasks
        self.register_buffer("_mean", torch.zeros(num_tasks, *shape).to(device))
        self.register_buffer("_var", torch.ones(num_tasks, *shape).to(device))
        self.register_buffer("_std", torch.ones(num_tasks, *shape).to(device))
        self.register_buffer(
            "count", torch.zeros(num_tasks, dtype=torch.long).to(device)
        )

    def forward(
        self, x: torch.Tensor, task_ids: torch.Tensor, center: bool = True
    ) -> torch.Tensor:
        """
        Normalize the input tensor `x` using statistics for the given `task_ids`.

        Args:
            x (torch.Tensor): Input tensor of shape [num_envs, *shape].
            task_ids (torch.Tensor): Tensor of task indices, shape [num_envs].
            center (bool): If True, center the data by subtracting the mean.
        """
        if x.shape[1:] != self.shape:
            raise ValueError(f"Expected input shape (*, {self.shape}), got {x.shape}")
        if x.shape[0] != task_ids.shape[0]:
            raise ValueError("Batch size of x and task_ids must match.")

        tids = task_ids.to(torch.long).view(-1)
        mean = self._mean[tids]
        std = self._std[tids]

        if self.training:
            self.update(x, tids)

        if center:
            return (x - mean) / (std + self.eps)
        else:
            return x / (std + self.eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor, task_ids: torch.Tensor):
        """Vectorized per-task running statistics update (zero loops, zero GPU-CPU syncs)."""
        tids = task_ids.to(torch.long).view(-1)
        B = tids.shape[0]
        T = self.num_tasks
        flat_dim = int(np.prod(self.shape))
        x64 = x.reshape(B, flat_dim).to(torch.float64)

        batch_count = torch.zeros(T, dtype=torch.float64, device=x.device)
        batch_count.scatter_add_(0, tids, torch.ones(B, dtype=torch.float64, device=x.device))

        tids_exp = tids.unsqueeze(1).expand(-1, flat_dim)
        batch_sum = torch.zeros((T, flat_dim), dtype=torch.float64, device=x.device)
        batch_sum.scatter_add_(0, tids_exp, x64)

        safe_bc = batch_count.clamp(min=1.0).unsqueeze(1)
        batch_mean = batch_sum / safe_bc

        centered = x64 - batch_mean[tids]
        batch_m2 = torch.zeros((T, flat_dim), dtype=torch.float64, device=x.device)
        batch_m2.scatter_add_(0, tids_exp, centered * centered)
        batch_var = batch_m2 / safe_bc

        old_count = self.count.to(torch.float64)
        new_count = old_count + batch_count
        safe_new_count = new_count.clamp(min=1.0).unsqueeze(1)

        old_mean = self._mean.reshape(T, flat_dim).to(torch.float64)
        old_var = self._var.reshape(T, flat_dim).to(torch.float64)

        bc = batch_count.unsqueeze(1)
        oc = old_count.unsqueeze(1)
        delta = batch_mean - old_mean
        new_mean = old_mean + delta * (bc / safe_new_count)
        m2 = old_var * oc + batch_var * bc + (delta * delta) * (oc * bc / safe_new_count)
        new_var = (m2 / safe_new_count).clamp(min=0.0)
        new_std = torch.sqrt(new_var)

        has_data = batch_count > 0
        if self.until is not None:
            has_data = has_data & (self.count < self.until)
        has_data_nd = has_data.view(T, *([1] * len(self.shape)))

        self._mean.copy_(torch.where(has_data_nd, new_mean.reshape(T, *self.shape).to(self._mean.dtype), self._mean))
        self._var.copy_(torch.where(has_data_nd, new_var.reshape(T, *self.shape).to(self._var.dtype), self._var))
        self._std.copy_(torch.where(has_data_nd, new_std.reshape(T, *self.shape).to(self._std.dtype), self._std))
        self.count.copy_(torch.where(has_data, self.count + batch_count.to(self.count.dtype), self.count))


class PerTaskRewardNormalizer(nn.Module):
    def __init__(
        self,
        num_tasks: int,
        gamma: float,
        device: torch.device,
        g_max: float = 10.0,
        epsilon: float = 1e-8,
        num_envs: int = None,
    ):
        """
        Per-task reward normalizer, motivation comes from BRC (https://arxiv.org/abs/2505.23150v1)
        """
        super().__init__()
        self.num_tasks = num_tasks
        self.gamma = gamma
        self.g_max = g_max
        self.epsilon = epsilon
        self.device = device

        # Kept for backwards checkpoint compatibility; actual per-env discounted return is in _env_G
        self.register_buffer("G", torch.zeros(num_tasks, device=device))
        # Per-task running-max of |G|
        self.register_buffer("G_r_max", torch.zeros(num_tasks, device=device))
        # Per-environment discounted return buffer (avoids multi-env scatter_ race condition)
        if num_envs is not None:
            self.register_buffer("_env_G", torch.zeros(num_envs, device=device), persistent=False)
        else:
            self._env_G = None
        # Use the vectorized per-task normalizer for the statistics of G
        self.G_rms = PerTaskEmpiricalNormalization(
            num_tasks=num_tasks, shape=(1,), device=device
        )

    @torch.no_grad()
    def reset_returns(self):
        """Zero out running per-environment discounted returns (e.g. after eval resets envs)."""
        if self._env_G is not None:
            self._env_G.zero_()
        self.G.zero_()

    def _scale_reward(
        self, rewards: torch.Tensor, task_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Scales rewards using per-task statistics.

        Args:
            rewards (torch.Tensor): Reward tensor, shape [num_envs].
            task_ids (torch.Tensor): Task indices, shape [num_envs].
        """
        tids = task_ids.to(torch.long).view(-1)
        std_for_batch = self.G_rms._std[tids].squeeze(-1)
        g_r_max_for_batch = self.G_r_max[tids]

        var_denominator = std_for_batch + self.epsilon
        min_required_denominator = g_r_max_for_batch / self.g_max
        denominator = torch.maximum(var_denominator, min_required_denominator)

        # Add a small epsilon to the final denominator to prevent division by zero
        # in case g_r_max is also zero.
        return rewards / (denominator + self.epsilon)

    @torch.no_grad()
    def update_stats(
        self, rewards: torch.Tensor, dones: torch.Tensor, task_ids: torch.Tensor
    ):
        """
        Updates the per-environment running discounted return and per-task statistics.
        Zero Python loops, zero GPU-CPU syncs, and race-free per-task max reduction.

        Args:
            rewards (torch.Tensor): Reward tensor, shape [num_envs].
            dones (torch.Tensor): Done tensor, shape [num_envs].
            task_ids (torch.Tensor): Task indices, shape [num_envs].
        """
        if not (rewards.shape == dones.shape == task_ids.shape):
            raise ValueError("rewards, dones, and task_ids must have the same shape.")

        tids = task_ids.to(torch.long).view(-1)
        rewards_f = rewards.float()
        if self._env_G is None or self._env_G.shape[0] != rewards_f.shape[0]:
            self._env_G = torch.zeros_like(rewards_f)

        # === Update per-environment running discounted return G ===
        self._env_G.mul_(self.gamma * (1.0 - dones.float())).add_(rewards_f)

        # === Update G_rms (vectorized per-task statistics of G) ===
        self.G_rms.update(self._env_G.unsqueeze(-1), tids)

        # === Update G_r_max (race-free per-task running max of |G|) ===
        self.G_r_max.scatter_reduce_(0, tids, torch.abs(self._env_G), reduce="amax", include_self=True)

    def forward(self, rewards: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        """
        Normalizes rewards using per-task statistics.

        Args:
            rewards (torch.Tensor): Reward tensor, shape [num_envs].
            task_ids (torch.Tensor): Task indices, shape [num_envs].
        """
        return self._scale_reward(rewards, task_ids)

class MTModelA2CContinuousLogStd(ModelA2CContinuousLogStd):
    # Multitask variance of the continuous_a2c_logstd model

    def __init__(self, network):
        super().__init__(network)

    def build(self, config):
        obs_shape = config['input_shape']
        normalize_value = config['normalize_value']
        normalize_input = config['normalize_input']
        value_size = config.get('value_size', 1)
        if 'task_indices' not in config:
            raise KeyError("task_indices not found for a multi task model")
        task_indices = config["task_indices"]
        task_embedding_dim = torch.unique(task_indices).shape[0]
        num_policies = config.get('num_policies', 0)
        return self.Network(self.network_builder.build(self.model_class, **config), obs_shape=obs_shape,
            normalize_value=normalize_value, normalize_input=normalize_input, value_size=value_size,
            task_embedding_dim=task_embedding_dim, num_policies=num_policies)

    class Network(MTModelNetwork):
        def __init__(self, a2c_network, **kwargs):
            MTModelNetwork.__init__(self, **kwargs)
            self.a2c_network = a2c_network

        def is_rnn(self):
            return self.a2c_network.is_rnn()
        
        def get_default_rnn_state(self):
            return self.a2c_network.get_default_rnn_state()            

        def get_value_layer(self):
            return self.a2c_network.get_value_layer()

        def kl(self, p_dict, q_dict):
            p = p_dict['logits']
            q = q_dict['logits']
            return divergence.d_kl_discrete(p, q)

        def forward(self, input_dict):
            is_train = input_dict.get('is_train', True)
            prev_actions = input_dict.get('prev_actions', None)
            # added task_indices
            task_indices = input_dict.get('task_indices', None)
            norm_task_indices = input_dict.get('norm_task_indices', task_indices)
            input_dict['obs'] = self.norm_obs(input_dict['obs'], task_indices, norm_task_indices)
            # ---------------------
            mu, logstd, value, states = self.a2c_network(input_dict)
            sigma = torch.exp(logstd)
            distr = torch.distributions.Normal(mu, sigma, validate_args=False)

            if is_train:
                entropy = distr.entropy().sum(dim=-1)
                prev_neglogp = self.neglogp(prev_actions, mu, sigma, logstd)
                result = {
                    'prev_neglogp' : torch.squeeze(prev_neglogp),
                    'values' : value,  # this is unnormalized value
                    'entropy' : entropy,
                    'rnn_states' : states,
                    'mus' : mu,
                    'sigmas' : sigma
                }                
                return result
            else:
                selected_action = distr.sample()
                neglogp = self.neglogp(selected_action, mu, sigma, logstd)
                result = {
                    'neglogpacs' : torch.squeeze(neglogp),
                    'values' : self.denorm_value(value, task_indices),
                    'actions' : selected_action,
                    'rnn_states' : states,
                    'mus' : mu,
                    'sigmas' : sigma
                }
                return result
            
        def neglogp(self, x, mean, std, logstd):
            z_score = (x - mean) / std

            unclipped_neglogp = 0.5 * (z_score**2).sum(dim=-1) \
                + 0.5 * np.log(2.0 * np.pi) * x.size()[-1] \
                + logstd.sum(dim=-1)
                
            return unclipped_neglogp

import copy
class MTModelSACContinuous(ModelSACContinuous):

    def __init__(self, network):
        ModelSACContinuous.__init__(self, 'sac')
        self.network_builder = network
        
    def build(self, config):
        obs_shape = config['input_shape']
        normalize_value = config['normalize_value']
        normalize_input = config['normalize_input']
        value_size = config.get('value_size', 1)
        if 'task_indices' not in config:
            raise KeyError("task_indices not found for a multi task model")
        task_indices = config["task_indices"]
        task_embedding_dim = torch.unique(task_indices).shape[0]
        return self.Network(self.network_builder.build(self.model_class, **config), obs_shape=obs_shape,
            normalize_value=normalize_value, normalize_input=normalize_input, value_size=value_size, task_embedding_dim=task_embedding_dim)
    
    class Network(MTModelNetwork):
        def __init__(self, sac_network,**kwargs):
            MTModelNetwork.__init__(self,**kwargs)
            self.sac_network = sac_network
            self.original_sac_network = copy.deepcopy(sac_network)
            self.kwargs = kwargs

        def critic(self, obs, action):
            return self.sac_network.critic(obs, action)

        def critic_target(self, obs, action):
            return self.sac_network.critic_target(obs, action)

        def actor(self, obs):
            return self.sac_network.actor(obs)
        
        def is_rnn(self):
            return False

        # for scaling replay ratio
        def reset_all_parameters(self):
            self.__init__(self.original_sac_network, **self.kwargs)
            self.running_mean_stds = self.running_mean_stds.to('cuda')
            self.value_mean_stds = self.value_mean_stds.to('cuda')

        def forward(self, input_dict):
            is_train = input_dict.pop('is_train', True)
            mu, sigma = self.sac_network(input_dict)
            dist = SquashedNormal(mu, sigma)
            return dist
    
class ModelFastTD3(BaseModel):

    def __init__(self, network):
        BaseModel.__init__(self, 'td3')
        self.network_builder = network
    
    class Network(BaseModelNetwork):
        def __init__(self, td3_network,**kwargs):
            BaseModelNetwork.__init__(self,**kwargs)
            self.td3_network = td3_network
            self.kwargs = kwargs

        def norm_obs(self, observation, update: bool = True):
            with torch.no_grad():
                if not self.normalize_input:
                    return observation
                if not update and self.running_mean_std.training:
                    self.running_mean_std.eval()
                    out = self.running_mean_std(observation)
                    self.running_mean_std.train()
                    return out
                return self.running_mean_std(observation)
            
        def critic(self, obs, action, task_indices=None):
            return self.td3_network.critic(obs, action, task_indices)

        def critic_target(self, obs, action, task_indices=None):
            return self.td3_network.critic_target(obs, action, task_indices)

        def actor(self, obs, task_indices=None):
            return self.td3_network.actor(obs, task_indices)
        
        def is_rnn(self):
            return False

        def forward(self, input_dict):
            return self.td3_network(input_dict)

class MTModelFastTD3Continuous(BaseModel):

    def __init__(self, network):
        BaseModel.__init__(self, 'td3')
        self.network_builder = network
    
    def build(self, config):
        obs_shape = config['input_shape']
        normalize_input = config['normalize_input']
        if 'task_indices' not in config:
            raise KeyError("task_indices not found for a multi task model")
        task_indices = config["task_indices"]
        task_embedding_dim = torch.unique(task_indices).shape[0]
        return self.Network(self.network_builder.build(self.model_class, **config), obs_shape=obs_shape,
            normalize_value=False, normalize_input=normalize_input, value_size=1, task_embedding_dim=task_embedding_dim)

    class Network(MTModelNetwork):
        def __init__(self, td3_network,**kwargs):
            MTModelNetwork.__init__(self,**kwargs)
            self.td3_network = td3_network
            self.kwargs = kwargs

        def critic(self, obs, action, task_indices=None):
            return self.td3_network.critic(obs, action, task_indices)

        def critic_target(self, obs, action, task_indices=None):
            return self.td3_network.critic_target(obs, action, task_indices)

        def actor(self, obs, task_indices=None):
            return self.td3_network.actor(obs, task_indices)
        
        def is_rnn(self):
            return False

        def forward(self, input_dict):
            return self.td3_network(input_dict)
    

class ModelParallelQ(BaseModel):

    def __init__(self, network):
        BaseModel.__init__(self, 'parallel-q')
        self.network_builder = network
    
    class Network(BaseModelNetwork):
        def __init__(self, parallel_q_network, **kwargs):
            BaseModelNetwork.__init__(self,**kwargs)
            self.parallel_q_network = parallel_q_network

        def norm_obs(self, observation, update: bool = True):
            with torch.no_grad():
                if not self.normalize_input:
                    return observation
                if not update and self.running_mean_std.training:
                    self.running_mean_std.eval()
                    out = self.running_mean_std(observation)
                    self.running_mean_std.train()
                    return out
                return self.running_mean_std(observation)

        def forward(self, input_dict):
            return self.parallel_q_network(input_dict)

        def is_rnn(self):
            return False

        def get_default_rnn_state(self):
            return None

        def critic(self, obs):
            return self.parallel_q_network.critic(obs)

class MTModelParallelQ(BaseModel):

    def __init__(self, network):
        BaseModel.__init__(self, 'parallel-q')
        self.network_builder = network
    
    def build(self, config):
        obs_shape = config['input_shape']
        normalize_value = False
        normalize_input = config['normalize_input']
        value_size = config.get('value_size', 1)
        if 'task_indices' not in config:
            raise KeyError("task embeddings must be true for a multi task model. check the task config file")
        task_indices = config["task_indices"]
        task_embedding_dim = torch.unique(task_indices).shape[0]
        return self.Network(self.network_builder.build(self.model_class, **config), obs_shape=obs_shape,
            normalize_value=normalize_value, normalize_input=normalize_input, value_size=value_size, task_embedding_dim=task_embedding_dim)

    class Network(MTModelNetwork):
        def __init__(self, parallel_q_network,**kwargs):
            MTModelNetwork.__init__(self,**kwargs)
            self.parallel_q_network = parallel_q_network

        def forward(self, input_dict):
            return self.parallel_q_network(input_dict)

        def is_rnn(self):
            return False

        def get_default_rnn_state(self):
            return None

        def critic(self, obs):
            return self.parallel_q_network.critic(obs)
        
class MTModelGRPOContinuousLogStd(BaseModel):
    def __init__(self, network,**kwargs):
        BaseModel.__init__(self, 'grpo')
        self.network_builder = network

    def build(self, config):
        obs_shape = config['input_shape']
        normalize_value = False                      # GRPO does not have a critic
        normalize_input = config['normalize_input']
        value_size = config.get('value_size', 1)
        if 'task_indices' not in config:
            raise KeyError("task_indices not found for a multi task model")
        task_indices = config["task_indices"]
        task_embedding_dim = torch.unique(task_indices).shape[0]
        return self.Network(self.network_builder.build(self.model_class, **config), obs_shape=obs_shape,
            normalize_value=normalize_value, normalize_input=normalize_input, value_size=value_size, task_embedding_dim=task_embedding_dim)

    class Network(MTModelNetwork):
        def __init__(self, grpo_network, **kwargs):
            MTModelNetwork.__init__(self, **kwargs)
            self.grpo_network = grpo_network

        def is_rnn(self):
            return self.grpo_network.is_rnn()
        
        def get_default_rnn_state(self):
            return self.grpo_network.get_default_rnn_state()            


        def kl(self, p_dict, q_dict):
            p = p_dict['logits']
            q = q_dict['logits']
            return divergence.d_kl_discrete(p, q)

        def forward(self, input_dict):
            is_train = input_dict.get('is_train', True)
            prev_actions = input_dict.get('prev_actions', None)
            # added task_indices
            task_indices = input_dict.get('task_indices', None)
            input_dict['obs'] = self.norm_obs(input_dict['obs'], task_indices)
            # ---------------------
            mu, logstd, states = self.grpo_network(input_dict)
            sigma = torch.exp(logstd)
            distr = torch.distributions.Normal(mu, sigma, validate_args=False)

            if is_train:
                entropy = distr.entropy().sum(dim=-1)
                prev_neglogp = self.neglogp(prev_actions, mu, sigma, logstd)
                result = {
                    'prev_neglogp' : torch.squeeze(prev_neglogp),
                    'entropy' : entropy,
                    'rnn_states' : states,
                    'mus' : mu,
                    'sigmas' : sigma
                }                
                return result
            else:
                selected_action = distr.sample()
                neglogp = self.neglogp(selected_action, mu, sigma, logstd)
                result = {
                    'neglogpacs' : torch.squeeze(neglogp),
                    'actions' : selected_action,
                    'rnn_states' : states,
                    'mus' : mu,
                    'sigmas' : sigma
                }
                return result
            
        def neglogp(self, x, mean, std, logstd):
            return 0.5 * (((x - mean) / std)**2).sum(dim=-1) \
                + 0.5 * np.log(2.0 * np.pi) * x.size()[-1] \
                + logstd.sum(dim=-1)
