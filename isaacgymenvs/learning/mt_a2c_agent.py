from typing import List, Tuple

from datetime import datetime
import math
from gym import spaces
import numpy as np
import os
import time

import torch 
from torch import optim
import torch.distributed as dist
from torch.nn import functional as F

from rl_games.algos_torch import a2c_continuous
from rl_games.algos_torch import torch_ext
from rl_games.algos_torch import central_value
from rl_games.common import a2c_common
from rl_games.common import common_losses
from rl_games.common import schedulers
from rl_games.algos_torch.a2c_continuous import A2CAgent
from rl_games.common import datasets
from isaacgymenvs.learning.mt_models import PerTaskRewardNormalizer

from .grad_mani import (
    _project_conflicting_fast,
    build_vmap_critic_grad_fn,
    cagrad_backward,
    extract_critic_chain,
    pcgrad_backward,
    vmap_cagrad_critic_backward,
    vmap_pcgrad_critic_backward,
)

def swap_and_flatten01(arr):
    """
    swap and then flatten axes 0 and 1
    """
    if arr is None:
        return arr
    s = arr.size()
    return arr.transpose(0, 1).reshape(s[0] * s[1], *s[2:])


def actor_loss_mt(
    old_action_neglog_probs_batch,
    action_neglog_probs,
    advantage,
    is_ppo,
    curr_e_clip,
    task_indices,
    num_tasks: int = 0,
):
    # Vectorized per-task advantage normalization (zero GPU-CPU syncs, torch.compile-friendly)
    tids = task_indices.to(torch.long).view(-1)
    T = num_tasks if num_tasks > 0 else int(tids.max().item()) + 1
    adv_f = advantage.float()
    if T == 1:
        # Avoid TorchInductor scatter_add_ miscompilation on size-1 output buffers (PyTorch 2.4)
        mean = adv_f.mean()
        centered = adv_f - mean
        denom = max(adv_f.numel() - 1, 1)
        std = torch.sqrt((centered * centered).sum() / float(denom))
        norm_adv = (centered / (std + 1e-8)).to(advantage.dtype)
    else:
        counts = torch.zeros(T, dtype=adv_f.dtype, device=adv_f.device)
        counts.scatter_add_(0, tids, torch.ones_like(adv_f))
        sums = torch.zeros(T, dtype=adv_f.dtype, device=adv_f.device)
        sums.scatter_add_(0, tids, adv_f)
        means = sums / counts.clamp(min=1.0)
        centered = adv_f - means[tids]
        m2 = torch.zeros(T, dtype=adv_f.dtype, device=adv_f.device)
        m2.scatter_add_(0, tids, centered * centered)
        stds = torch.sqrt((m2 / (counts - 1.0).clamp(min=1.0)).clamp(min=0.0))
        norm_adv = (centered / (stds[tids] + 1e-8)).to(advantage.dtype)

    if is_ppo:
        ratio = torch.exp(old_action_neglog_probs_batch - action_neglog_probs)
        surr1 = norm_adv * ratio
        surr2 = norm_adv * torch.clamp(ratio, 1.0 - curr_e_clip, 1.0 + curr_e_clip)
        a_loss = torch.max(-surr1, -surr2)
    else:
        a_loss = (action_neglog_probs * norm_adv)

    return a_loss


class CappedAdaptiveScheduler(schedulers.RLScheduler):
    """KL-adaptive LR scheduler with configurable min/max bounds and step factor."""

    def __init__(self, kl_threshold=0.008, min_lr=1e-6, max_lr=1e-2, lr_factor=1.5):
        super().__init__()
        self.kl_threshold = float(kl_threshold)
        self.min_lr = float(min_lr)
        self.max_lr = float(max_lr)
        self.lr_factor = float(lr_factor)

    def update(self, current_lr, entropy_coef, epoch, frames, kl_dist, **kwargs):
        lr = current_lr
        if kl_dist > (2.0 * self.kl_threshold):
            lr = max(current_lr / self.lr_factor, self.min_lr)
        if kl_dist < (0.5 * self.kl_threshold):
            lr = min(current_lr * self.lr_factor, self.max_lr)
        return lr, entropy_coef


class CosineScheduler(schedulers.RLScheduler):
    """Epoch-based cosine annealing LR schedule with optional linear warmup."""

    def __init__(self, start_lr, max_epochs, min_lr=1e-4, warmup_epochs=0):
        super().__init__()
        self.start_lr = float(start_lr)
        self.max_epochs = max(int(max_epochs), 1)
        self.min_lr = float(min_lr)
        self.warmup_epochs = max(int(warmup_epochs), 0)

    def update(self, current_lr, entropy_coef, epoch, frames, kl_dist, **kwargs):
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            lr = self.start_lr * float(epoch + 1) / float(self.warmup_epochs)
        else:
            denom = max(self.max_epochs - self.warmup_epochs, 1)
            progress = min(max((epoch - self.warmup_epochs) / float(denom), 0.0), 1.0)
            lr = self.min_lr + 0.5 * (self.start_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))
        return lr, entropy_coef


class MTA2CAgent(A2CAgent):
    _supports_torch_compile = True

    def __init__(self, base_name, params):
        a2c_common.ContinuousA2CBase.__init__(self, base_name, params)
        lr_schedule = self.config.get('lr_schedule', 'fixed')
        if lr_schedule == 'adaptive':
            self.scheduler = CappedAdaptiveScheduler(
                kl_threshold=self.kl_threshold,
                min_lr=self.config.get('min_lr', 1e-6),
                max_lr=self.config.get('max_lr', 1e-2),
                lr_factor=self.config.get('lr_factor', 1.5),
            )
        elif lr_schedule == 'cosine':
            self.scheduler = CosineScheduler(
                start_lr=float(self.config['learning_rate']),
                max_epochs=int(self.max_epochs),
                min_lr=self.config.get('min_lr', 1e-4),
                warmup_epochs=self.config.get('warmup_epochs', 0),
            )
        obs_shape = self.obs_shape
        self.shuffle_data = self.config.get('shuffle_data', False)
        self.normalize_reward = self.config.get('normalize_reward', False)

        self.all_task_indices : torch.Tensor = self.vec_env.env.extras["task_indices"]
        self.ordered_task_names : list[str] = self.vec_env.env.extras["ordered_task_names"]

        learn_task_embedding = self.config.get('learn_task_embedding', False)
        '''
        if learn_task_embedding is True, we will use the task embedding dim in the config
        otherwise the task_embedding_dim is the dim from the one hot encoding of the task indices
        '''
        if learn_task_embedding:
            task_embedding_dim = self.config['task_embedding_dim']
        else: 
            task_embedding_dim = torch.unique(self.all_task_indices).shape[0]
        
        # this is the arguments for building the network
        build_config = {
            'actions_num' : self.actions_num,
            'input_shape' : obs_shape,
            'num_seqs' : self.num_actors * self.num_agents,
            'value_size': self.env_info.get('value_size',1),
            'normalize_value' : self.normalize_value,
            'normalize_input': self.normalize_input,
            'learn_task_embedding': learn_task_embedding,
            'task_indices': self.all_task_indices,
            'task_embedding_dim': task_embedding_dim,
            'ordered_task_names': self.ordered_task_names,
            'device': self.ppo_device
        }
        
        self.model = self.network.build(build_config)
        self.model.to(self.ppo_device)
        self.num_tasks = int(torch.unique(self.all_task_indices).shape[0])
        self.states = None
        self.init_rnn_from_model(self.model)
        self.last_lr = float(self.last_lr)
        self.bound_loss_type = self.config.get('bound_loss_type', 'bound') # 'regularisation' or 'bound'
        use_fused_adam = str(self.ppo_device).startswith('cuda')
        self.optimizer = optim.Adam(
            self.model.parameters(),
            float(self.last_lr),
            eps=1e-08,
            weight_decay=self.weight_decay,
            fused=use_fused_adam,
        )

        # Compile the feedforward actor-critic network + PPO actor loss in-place (preserves state_dict keys)
        if not self._supports_torch_compile:
            params.setdefault('config', {})['torch_compile'] = False
        self.use_torch_compile = (
            bool(self.config.get('use_torch_compile', True))
            and self._supports_torch_compile
            and str(self.ppo_device).startswith('cuda')
            and not self.is_rnn
        )
        if self.use_torch_compile and hasattr(self.model, 'a2c_network'):
            self.model.a2c_network.compile()

        if self.has_central_value:
            cv_config = {
                'state_shape' : self.state_shape, 
                'value_size' : self.value_size,
                'ppo_device' : self.ppo_device, 
                'num_agents' : self.num_agents, 
                'horizon_length' : self.horizon_length,
                'num_actors' : self.num_actors, 
                'num_actions' : self.actions_num, 
                'seq_length' : self.seq_length,
                'normalize_value' : self.normalize_value,
                'network' : self.central_value_config['network'],
                'config' : self.central_value_config, 
                'writter' : self.writer,
                'max_epochs' : self.max_epochs,
                'multi_gpu' : self.multi_gpu,
                'zero_rnn_on_done' : self.zero_rnn_on_done
            }
            self.central_value_net = central_value.CentralValueTrain(**cv_config).to(self.ppo_device)

        self.use_experimental_cv = self.config.get('use_experimental_cv', True)
        self.dataset = datasets.PPODataset(self.batch_size, self.minibatch_size, self.is_discrete, self.is_rnn, self.ppo_device, self.seq_length)
        # change it to list of mean_std models
        if self.normalize_value:
            self.value_mean_stds = self.central_value_net.model.value_mean_stds if self.has_central_value else self.model.value_mean_stds

        if self.normalize_reward:
            self.reward_normalizer = PerTaskRewardNormalizer(torch.unique(self.all_task_indices).shape[0], self.gamma, device=self.ppo_device).to(self.ppo_device)

        self.evaluation_interval = self.config.get("evaluation_interval", 1000)

        self.has_value_loss = self.use_experimental_cv or not self.has_central_value
        self.algo_observer.after_init(self)
        self.actor_loss_func = torch.compile(actor_loss_mt) if self.use_torch_compile else actor_loss_mt

    def restore(self, fn):
        # weights = torch.load(fn, map_location=self.device)
        weights = torch.load(fn)
        self.set_weights(weights)

    def set_weights(self, weights):
        stripped_to_model_key = {k.replace("_orig_mod.", ""): k for k in self.model.state_dict().keys()}
        new_weight_dict = {}
        for k, v in weights['model'].items():
            if "value_mean_stds" in k and "critic" in k:  # don't load critic and running mean of the value
                continue
            target_k = stripped_to_model_key.get(k.replace("_orig_mod.", ""), k)
            new_weight_dict[target_k] = v
        self.model.load_state_dict(new_weight_dict, strict=False)
        if self.normalize_input and 'running_mean_std' in weights:
            self.model.running_mean_std.load_state_dict(
                weights['running_mean_std'])

    def inner_play_steps(self):
        update_list = self.update_list

        step_time = 0.0

        for n in range(self.horizon_length):
            if self.use_action_masks:
                masks = self.vec_env.get_action_masks()
                res_dict = self.get_masked_action_values(self.obs, masks)
            else:
                res_dict = self.get_action_values(self.obs) # calls the model to sample an action (is_train=False)
            self.experience_buffer.update_data('obses', n, self.obs['obs'])
            self.experience_buffer.update_data('dones', n, self.dones)

            for k in update_list:
                self.experience_buffer.update_data(k, n, res_dict[k]) 
            if self.has_central_value:
                self.experience_buffer.update_data('states', n, self.obs['states'])

            step_time_start = time.time()
            self.obs, rewards, self.dones, infos = self.env_step(res_dict['actions'])
            step_time_end = time.time()

            step_time += (step_time_end - step_time_start)

            shaped_rewards = self.rewards_shaper(rewards)
            if self.value_bootstrap and 'time_outs' in infos:
                shaped_rewards += self.gamma * res_dict['values'] * self.cast_obs(infos['time_outs']).unsqueeze(1).float()

            if self.normalize_reward:
                self.reward_normalizer.update_stats(
                    shaped_rewards.squeeze(-1),
                    self.dones,
                    self.all_task_indices
                )
            self.experience_buffer.update_data('rewards', n, shaped_rewards)

            self.current_rewards += rewards
            self.current_shaped_rewards += shaped_rewards
            self.current_lengths += 1
            all_done_indices = self.dones.nonzero(as_tuple=False)
            env_done_indices = all_done_indices[::self.num_agents]

            # env_done_indices = env_done_indices[env_done_indices < 512]
     
            # self.game_rewards.update(self.current_rewards[:512][env_done_indices])
            # self.game_shaped_rewards.update(self.current_shaped_rewards[:512][env_done_indices])
            # self.game_lengths.update(self.current_lengths[:512][env_done_indices])
            self.game_rewards.update(self.current_rewards[env_done_indices])
            self.game_shaped_rewards.update(self.current_shaped_rewards[env_done_indices])
            self.game_lengths.update(self.current_lengths[env_done_indices])
            self.algo_observer.process_infos(infos, env_done_indices)

            not_dones = 1.0 - self.dones.float()

            self.current_rewards = self.current_rewards * not_dones.unsqueeze(1)
            self.current_shaped_rewards = self.current_shaped_rewards * not_dones.unsqueeze(1)
            self.current_lengths = self.current_lengths * not_dones

        last_values = self.get_values(self.obs)

        if self.normalize_reward:
            mb_rewards = self.experience_buffer.tensor_dict['rewards']
            for n in range(self.horizon_length):
                # Apply the normalization
                mb_rewards[n] = self.reward_normalizer(
                    mb_rewards[n].squeeze(-1),
                    self.all_task_indices
                ).unsqueeze(-1)

        fdones = self.dones.float()
        mb_fdones = self.experience_buffer.tensor_dict['dones'].float()
        mb_values = self.experience_buffer.tensor_dict['values']
        mb_rewards = self.experience_buffer.tensor_dict['rewards']
        mb_advs = self.discount_values(fdones, last_values, mb_fdones, mb_values, mb_rewards)
        mb_returns = mb_advs + mb_values

        batch_dict = self.experience_buffer.get_transformed_list(swap_and_flatten01, self.tensor_list)
        batch_dict['returns'] = swap_and_flatten01(mb_returns)
        batch_dict['played_frames'] = self.batch_size
        batch_dict['step_time'] = step_time

        return batch_dict
        
    def play_steps(self):
        # collect task indices in `play_steps`
        batch_dict = self.inner_play_steps()
        # assuming `task_indices` unchanged during the time horizon length
        task_indices = self.vec_env.env.extras["task_indices"]
        arr = task_indices.unsqueeze(0).expand(self.horizon_length, -1)
        s = arr.size()
        batch_dict["task_indices"] = arr.transpose(0, 1).reshape(s[0] * s[1], *s[2:])
        return batch_dict

    def play_steps_rnn(self):
        # recurrent rollout. We reuse rl_games' play_steps_rnn (which manages the per-sequence
        # rnn state buffers and zero-on-done resets, and calls our task-aware get_action_values /
        # env_step) and only append the per-env task indices, flattened to match swap_and_flatten01
        # (env-major) exactly like the feedforward play_steps above.
        assert not self.normalize_reward, (
            "Per-task reward normalization is not yet supported with a recurrent (RNN) critic"
        )
        batch_dict = super().play_steps_rnn()
        task_indices = self.vec_env.env.extras["task_indices"]
        arr = task_indices.unsqueeze(0).expand(self.horizon_length, -1)
        s = arr.size()
        batch_dict["task_indices"] = arr.transpose(0, 1).reshape(s[0] * s[1], *s[2:])
        return batch_dict
    
    def prepare_dataset(self, batch_dict):
        obses = batch_dict['obses']
        returns = batch_dict['returns']
        dones = batch_dict['dones']
        values = batch_dict['values']
        actions = batch_dict['actions']
        neglogpacs = batch_dict['neglogpacs']
        mus = batch_dict['mus']
        sigmas = batch_dict['sigmas']
        rnn_states = batch_dict.get('rnn_states', None)
        rnn_masks = batch_dict.get('rnn_masks', None)
        task_indices = batch_dict["task_indices"]

        advantages = returns - values

        if self.normalize_value:
            self.value_mean_stds.train()
            values = self.value_mean_stds(values, task_indices)
            returns = self.value_mean_stds(returns, task_indices)
            self.value_mean_stds.eval()

        advantages = torch.sum(advantages, axis=1)

        if self.normalize_advantage:
            if self.is_rnn and rnn_masks is not None:
                if self.normalize_rms_advantage:
                    advantages = self.advantage_mean_std(advantages, mask=rnn_masks)
                else:
                    advantages = torch_ext.normalization_with_masks(advantages, rnn_masks)
            else:
                if self.normalize_rms_advantage:
                    advantages = self.advantage_mean_std(advantages)
                else:
                    if os.getenv("LOCAL_RANK") and os.getenv("WORLD_SIZE"):
                        mean, var, _ = torch_ext.dist_mean_var_count(advantages.mean(), advantages.var(), len(advantages))
                        std = torch.sqrt(var)
                    else:
                        mean, std = advantages.mean(), advantages.std()
                    advantages = (advantages - mean) / (std + 1e-8)

        # shuffle before adding to the dataset.
        #  - feedforward: shuffle per transition.
        #  - RNN: shuffle at the SEQUENCE granularity. The PPODataset forms each minibatch from a
        #    contiguous slice of sequences, so with contiguous per-task env blocks an unshuffled
        #    batch yields single-task minibatches -> the shared trunk catastrophically interferes
        #    across tasks (8 task-0 steps, then 8 task-1, ...). Permuting whole sequences mixes
        #    tasks in every minibatch while keeping each sequence's timesteps contiguous (required
        #    for BPTT) and its per-sequence rnn_state aligned.
        rnn_states_out = rnn_states
        if self.is_rnn:
            if self.shuffle_data and rnn_states is not None:
                num_seqs = len(advantages) // self.seq_length
                seq_perm = torch.randperm(num_seqs, device=advantages.device)
                perm = (
                    seq_perm.unsqueeze(1) * self.seq_length
                    + torch.arange(self.seq_length, device=advantages.device)
                ).view(-1)
                rnn_states_out = [s[:, seq_perm].contiguous() for s in rnn_states]
            else:
                perm = torch.arange(len(advantages), device=advantages.device)
        elif self.shuffle_data:
            perm = torch.randperm(len(advantages), device=advantages.device)
        else:
            perm = torch.arange(len(advantages), device=advantages.device)
        dataset_dict = {}
        dataset_dict['old_values'] = values[perm]
        dataset_dict['old_logp_actions'] = neglogpacs[perm]
        dataset_dict['advantages'] = advantages[perm]
        dataset_dict['returns'] = returns[perm]
        dataset_dict['actions'] = actions[perm]
        dataset_dict['obs'] = obses[perm]
        dataset_dict['dones'] = dones[perm]
        # rnn_states: a list of per-sequence state tensors [num_layers, num_seqs, units],
        # reordered by the same sequence permutation as the transitions above.
        dataset_dict['rnn_states'] = rnn_states_out
        dataset_dict['rnn_masks'] = rnn_masks[perm] if rnn_masks is not None else None
        dataset_dict['mu'] = mus[perm]
        dataset_dict['sigma'] = sigmas[perm]

        self.dataset.update_values_dict(dataset_dict)

        if self.has_central_value:
            dataset_dict = {}
            dataset_dict['old_values'] = values[perm]
            dataset_dict['advantages'] = advantages[perm]
            dataset_dict['returns'] = returns[perm]
            dataset_dict['actions'] = actions[perm]
            dataset_dict['obs'] = batch_dict['states'][perm]
            dataset_dict['dones'] = dones[perm]
            dataset_dict['rnn_masks'] = rnn_masks[perm]
            self.central_value_net.update_dataset(dataset_dict)

        self.dataset.values_dict["task_indices"] = batch_dict["task_indices"][perm]

    def env_reset(self):
        obs = self.vec_env.reset()
        obs.update({
            "task_indices": self.vec_env.env.extras["task_indices"]
        })
        obs = self.obs_to_tensors(obs)
        return obs

    def env_step(self, actions):
        actions = self.preprocess_actions(actions)
        obs, rewards, dones, infos = self.vec_env.step(actions)
        obs.update({
            "task_indices": self.vec_env.env.extras["task_indices"]
        })

        if self.is_tensor_obses:
            if self.value_size == 1:
                rewards = rewards.unsqueeze(1)
            return self.obs_to_tensors(obs), rewards.to(self.ppo_device), dones.to(self.ppo_device), infos
        else:
            if self.value_size == 1:
                rewards = np.expand_dims(rewards, axis=1)
            return self.obs_to_tensors(obs), torch.from_numpy(rewards).to(self.ppo_device).float(), torch.from_numpy(dones).to(self.ppo_device), infos
        
    def get_values(self, obs):
        with torch.no_grad():
            if self.has_central_value:
                states = obs['states']
                self.central_value_net.eval()
                input_dict = {
                    'is_train': False,
                    'states' : states,
                    'actions' : None,
                    'is_done': self.dones,
                }
                value = self.get_central_value(input_dict)
            else:
                self.model.eval()
                processed_obs = self._preproc_obs(obs['obs'])
                input_dict = {
                    'is_train': False,
                    'prev_actions': None, 
                    'obs' : processed_obs,
                    'rnn_states' : self.rnn_states,
                    'task_indices': obs['task_indices']
                }
                result = self.model(input_dict)
                value = result['values']
            return value
        
    def backward(self, a_loss, c_loss, entropy, b_loss, task_indices):
        # this is equally weight grads from all the tasks
        loss = a_loss + 0.5 * c_loss * self.critic_coef - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef
        self.scaler.scale(loss.mean()).backward()

    def get_action_values(self, obs):
        processed_obs = self._preproc_obs(obs['obs'])
        self.model.eval()
        input_dict = {
            'is_train': False,
            'prev_actions': None, 
            'obs' : processed_obs,
            'rnn_states' : self.rnn_states,
            'task_indices': obs['task_indices']
        }

        with torch.no_grad():
            res_dict = self.model(input_dict)
            if self.has_central_value:
                states = obs['states']
                input_dict = {
                    'is_train': False,
                    'states' : states,
                }
                value = self.get_central_value(input_dict)
                res_dict['values'] = value
        return res_dict
    
    def compute_loss(self, input_dict):
        value_preds_batch = input_dict['old_values']
        old_action_log_probs_batch = input_dict['old_logp_actions']
        advantage = input_dict['advantages']
        return_batch = input_dict['returns']
        actions_batch = input_dict['actions']
        task_indices = input_dict['task_indices']
        obs_batch = input_dict['obs']
        obs_batch = self._preproc_obs(obs_batch)

        curr_e_clip = self.e_clip

        batch_dict = {
            'is_train': True,
            'prev_actions': actions_batch,
            'obs' : obs_batch,
            'task_indices': task_indices
        }

        if self.is_rnn:
            # feed the recurrent critic its per-sequence states + the BPTT window so it can
            # unroll over the sequence (and reset on dones) during the update
            batch_dict['rnn_states'] = input_dict['rnn_states']
            batch_dict['dones'] = input_dict['dones']
            batch_dict['seq_length'] = self.seq_length

        with torch.cuda.amp.autocast(enabled=self.mixed_precision):
            res_dict = self.model(batch_dict)
            action_log_probs = res_dict['prev_neglogp']
            values = res_dict['values']
            entropy = res_dict['entropy']
            mu = res_dict['mus']
            sigma = res_dict['sigmas']

            a_loss = self.actor_loss_func(
                old_action_log_probs_batch,
                action_log_probs,
                advantage,
                self.ppo,
                curr_e_clip,
                task_indices,
                self.num_tasks,
            )

            if self.has_value_loss:
                c_loss = common_losses.critic_loss(self.model, value_preds_batch, values, curr_e_clip, return_batch, self.clip_value).squeeze(-1)
            else:
                c_loss = torch.zeros(1, device=self.ppo_device)
            if self.bound_loss_type == 'regularisation':
                b_loss = self.reg_loss(mu)
            elif self.bound_loss_type == 'bound':
                b_loss = self.bound_loss(mu)
            else:
                b_loss = torch.zeros(1, device=self.ppo_device)

            loss = a_loss + 0.5 * c_loss * self.critic_coef - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef

        return loss, (mu, sigma, action_log_probs), (a_loss, c_loss, entropy, b_loss)
    
    def calc_gradients(self, input_dict):
        value_preds_batch = input_dict['old_values']
        old_action_log_probs_batch = input_dict['old_logp_actions']
        advantage = input_dict['advantages']
        old_mu_batch = input_dict['mu']
        old_sigma_batch = input_dict['sigma']
        return_batch = input_dict['returns']
        actions_batch = input_dict['actions']
        task_indices = input_dict['task_indices']
        obs_batch = input_dict['obs']
        obs_batch = self._preproc_obs(obs_batch)
        
        lr_mul = 1.0
        curr_e_clip = self.e_clip

        rnn_masks = None
        if self.is_rnn:
            rnn_masks = input_dict['rnn_masks']

        loss, (mu, sigma, action_log_probs), (a_loss, c_loss, entropy, b_loss) = self.compute_loss(input_dict)
            
        if self.multi_gpu:
            self.optimizer.zero_grad()
        else:
            for param in self.model.parameters():
                param.grad = None
        
        self.backward(a_loss, c_loss, entropy, b_loss, task_indices)
        # self.scaler.scale(loss).backward()
        
        #TODO: Refactor this ugliest code of they year
        self.trancate_gradients_and_step()

        # import ipdb ; ipdb.set_trace()

        with torch.no_grad():
            reduce_kl = rnn_masks is None
            kl_dist = torch_ext.policy_kl(mu.detach(), sigma.detach(), old_mu_batch, old_sigma_batch, reduce_kl)
            if rnn_masks is not None:
                kl_dist = (kl_dist * rnn_masks).sum() / rnn_masks.numel()  #/ sum_mask

        self.diagnostics.mini_batch(self,
        {
            'values' : value_preds_batch,
            'returns' : return_batch,
            'new_neglogp' : action_log_probs,
            'old_neglogp' : old_action_log_probs_batch,
            'masks' : rnn_masks
        }, curr_e_clip, 0)      

        self.train_result = (a_loss, c_loss, entropy, \
            kl_dist, self.last_lr, lr_mul, \
            mu.detach(), sigma.detach(), b_loss)
        
    def evaluate(self):
        """
        Evaluates the given policy on a separate, deterministic evaluation environment.
        A single rollout is performed, and each parallel environment is treated as one trial.

        Returns:
            A dictionary containing aggregated evaluation metrics.
        """
        print("\n--- Starting Evaluation ---")

        # Reset all parallel environments in the evaluation VecTask
        eval_env = self.vec_env.env
        eval_env.reset_idx(torch.arange(self.num_actors, device=self.device))
        obs = self.env_reset()

        # Buffers to store the total reward and final success state for each parallel env
        episode_rewards = torch.zeros(self.num_actors, device=self.device)
        # Success is counted if it happens at any point in the episode
        episode_successes = torch.zeros(self.num_actors, device=self.device, dtype=torch.bool)

        # --- Run one full rollout for all parallel environments ---
        for _ in range(eval_env.max_episode_length):
            # Get actions from the policy
            with torch.no_grad():
                res_dict = self.get_action_values(obs)
                actions = res_dict['actions']

            # Step the evaluation environment
            obs, rewards, self.dones, infos = self.env_step(actions)
            if 'episode' in infos and 'success' in infos['episode']:
                success = infos['episode']['success']
            else:
                success = torch.zeros_like(episode_successes)

            episode_rewards += rewards.squeeze(-1)
            episode_successes = torch.logical_or(episode_successes, success)

        # --- Aggregate and Report Final Metrics ---
        eval_metrics = {}
        print("--- Evaluation Summary ---")
        
        # Iterate through each task
        for task_idx in torch.unique(self.all_task_indices):
            task_name = self.ordered_task_names[task_idx.item()]
            
            # Find all parallel environments that correspond to this task
            task_env_indices = (self.all_task_indices == task_idx).nonzero(as_tuple=False).squeeze(-1)

            if task_env_indices.numel() > 0:
                # Calculate the mean success and reward for this task's trials
                task_success_rate = episode_successes[task_env_indices].float().mean().item()
                task_avg_reward = episode_rewards[task_env_indices].mean().item()
                
                # Store metrics for logging (e.g., with TensorBoard)
                eval_metrics[f'eval/{task_name}/success_rate'] = task_success_rate
                eval_metrics[f'eval/{task_name}/avg_reward'] = task_avg_reward
                
                print(f"  Task: {task_name:<25} | Avg Success Rate: {task_success_rate:.4f} | Avg Reward: {task_avg_reward:.4f}")

        # Calculate overall average success rate across all tasks and trials
        overall_avg_success = episode_successes.float().mean().item()
        eval_metrics['eval/overall_success_rate'] = overall_avg_success
        print(f"\nOverall Average Success Rate: {overall_avg_success:.4f}\n")

        print("\n--- Evaluation Complete ---\n")

        return eval_metrics

    def train_epoch(self):
        # even though it is PPO like
        # the algorithm does not update on the same batch of data more than once
        # We need to figure out a way to shuffle the data
        self.vec_env.set_train_info(self.frame, self)

        self.set_eval()
        play_time_start = time.time()
        with torch.no_grad():
            if self.is_rnn:
                batch_dict = self.play_steps_rnn()
            else:
                batch_dict = self.play_steps()

        play_time_end = time.time()
        update_time_start = time.time()
        rnn_masks = batch_dict.get('rnn_masks', None)

        self.set_train()
        self.curr_frames = batch_dict.pop('played_frames')
        self.prepare_dataset(batch_dict)
        self.algo_observer.after_steps()
        if self.has_central_value:
            self.train_central_value()

        a_losses = []
        c_losses = []
        b_losses = []
        entropies = []
        kls = []

        for mini_ep in range(0, self.mini_epochs_num):
            ep_kls = []
            for i in range(len(self.dataset)):
                a_loss, c_loss, entropy, kl, last_lr, lr_mul, cmu, csigma, b_loss = self.train_actor_critic(self.dataset[i])
                a_losses.append(a_loss)
                c_losses.append(c_loss)
                ep_kls.append(kl)
                entropies.append(entropy)
                if self.bounds_loss_coef is not None:
                    b_losses.append(b_loss)

                self.dataset.update_mu_sigma(cmu, csigma)
                if self.schedule_type == 'legacy':
                    av_kls = kl
                    if self.multi_gpu:
                        dist.all_reduce(kl, op=dist.ReduceOp.SUM)
                        av_kls /= self.world_size
                    self.last_lr, self.entropy_coef = self.scheduler.update(self.last_lr, self.entropy_coef, self.epoch_num, 0, av_kls.item())
                    self.update_lr(self.last_lr)

            av_kls = torch_ext.mean_list(ep_kls)
            if self.multi_gpu:
                dist.all_reduce(av_kls, op=dist.ReduceOp.SUM)
                av_kls /= self.world_size
            if self.schedule_type == 'standard':
                self.last_lr, self.entropy_coef = self.scheduler.update(self.last_lr, self.entropy_coef, self.epoch_num, 0, av_kls.item())
                self.update_lr(self.last_lr)

            kls.append(av_kls)
            self.diagnostics.mini_epoch(self, mini_ep)
            if self.normalize_input:
                self.model.running_mean_stds.eval()

        update_time_end = time.time()
        play_time = play_time_end - play_time_start
        update_time = update_time_end - update_time_start
        total_time = update_time_end - play_time_start

        # if self.epoch_num %  self.evaluation_interval == 0: 
        #     self.evaluate()
        #     # hacky way to reset the environment after evaluation
        #     self.vec_env.env.reset_idx(torch.arange(self.num_actors, device=self.device))
        #     self.vec_env.env.compute_observations()
        #     self.obs = self.env_reset()  # Reset the environment after evaluation

        #      # randomize progress_buf again
        #     total_count = 0
        #     for tid, env_count in zip(self.vec_env.env.task_idx, self.vec_env.env.task_env_count):
        #         self.vec_env.env.env_id_to_task_id[total_count:total_count+env_count] = [tid for _ in range(env_count)]
        #         # exempted_init_at_random_progress_tasks is a list of task ids that should not be initialized at random progress
        #         if not self.vec_env.env.init_at_random_progress or tid in self.vec_env.env.exempted_init_at_random_progress_tasks:
        #             self.vec_env.env.progress_buf[total_count:total_count+env_count] = 0
        #         else:
        #             self.vec_env.env.progress_buf[total_count:total_count+env_count] = torch.randint_like(self.vec_env.env.progress_buf[total_count:total_count+env_count], high=int(self.vec_env.env.max_episode_length))
                    
        #         total_count += env_count

        return batch_dict['step_time'], play_time, update_time, total_time, a_losses, c_losses, b_losses, entropies, kls, last_lr, lr_mul


class PCGradA2CAgent(MTA2CAgent):
    def __init__(self, base_name, params):
        pcgrad_cfg = params["config"]["pcgrad"]
        self.manipulate_actor_gradient = pcgrad_cfg.get("manipulate_actor_gradient", False)
        self.manipulate_critic_gradient = pcgrad_cfg.get("manipulate_critic_gradient", True)
        self.extra_loss_task = pcgrad_cfg.get("extra_loss_task", False)
        use_fast_pcgrad = pcgrad_cfg.get("use_fast_pcgrad", True)
        self._supports_torch_compile = (
            use_fast_pcgrad
            and self.manipulate_critic_gradient
            and not self.manipulate_actor_gradient
            and not self.extra_loss_task
        )
        super().__init__(base_name, params)

        raw_model = getattr(self.model, '_orig_mod', self.model)
        a2c_net = getattr(raw_model.a2c_network, '_orig_mod', raw_model.a2c_network)
        self._critic_chain = (
            extract_critic_chain(a2c_net)
            if (self._supports_torch_compile and not self.is_rnn)
            else None
        )
        self._use_vmap_critic = self._critic_chain is not None
        self._vmap_critic_grad_fn = None
        self._pcgrad_proj_fn = None
        if self._use_vmap_critic:
            self._vmap_critic_grad_fn = build_vmap_critic_grad_fn(
                self._critic_chain,
                curr_e_clip=self.e_clip,
                clip_value=self.clip_value,
                use_compile=self.use_torch_compile,
            )
            self._pcgrad_proj_fn = (
                torch.compile(_project_conflicting_fast)
                if self.use_torch_compile
                else _project_conflicting_fast
            )
        elif self._supports_torch_compile:
            params.setdefault('config', {})['torch_compile'] = False
            self.use_torch_compile = False
        self._use_fast_proj = use_fast_pcgrad
        self._last_critic_batch = None

    def compute_loss(self, input_dict):
        out = super().compute_loss(input_dict)
        if self._use_vmap_critic:
            raw_model = getattr(self.model, '_orig_mod', self.model)
            obs_batch = self._preproc_obs(input_dict['obs'])
            task_indices = input_dict['task_indices']
            obs_norm = raw_model.norm_obs(obs_batch, task_indices, task_indices, update=False).detach()
            self._last_critic_batch = (obs_norm, input_dict['old_values'], input_dict['returns'])
        return out

    def backward(self, a_loss, c_loss, entropy, b_loss, task_indices):
        if self._use_vmap_critic:
            actor_loss = torch.mean(a_loss - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef)
            self.scaler.scale(actor_loss).backward()
            grad_scale = float(self.scaler.get_scale()) if self.mixed_precision else 1.0
            obs_norm, old_values, returns = self._last_critic_batch
            vmap_pcgrad_critic_backward(
                self._vmap_critic_grad_fn,
                self._critic_chain,
                obs_norm,
                old_values,
                returns,
                task_indices,
                self.num_tasks,
                proj_fn=self._pcgrad_proj_fn,
                grad_scale=grad_scale,
            )
            return

        critic_parameters = []
        other_parameters = []
        for n, p in self.model.named_parameters():
            if 'critic' in n or 'value' in n:
                critic_parameters.append(p)
            else:
                other_parameters.append(p)

        if self.manipulate_actor_gradient:
            if self.extra_loss_task:
                pcgrad_backward(a_loss, [entropy, b_loss], task_indices, other_parameters, use_fast_proj=self._use_fast_proj)
            else:
                pcgrad_backward(a_loss - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef,
                     [], task_indices, other_parameters, use_fast_proj=self._use_fast_proj)
        else:
            torch.mean(a_loss - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef).backward()
                
        if self.manipulate_critic_gradient:
            pcgrad_backward(c_loss, [], task_indices, critic_parameters, use_fast_proj=self._use_fast_proj)
        else:
            torch.mean(c_loss).backward()


class CAGradA2CAgent(MTA2CAgent):
    def __init__(self, base_name, params):
        cagrad_cfg = params["config"]["cagrad"]
        self.manipulate_actor_gradient = cagrad_cfg.get("manipulate_actor_gradient", True)
        self.manipulate_critic_gradient = cagrad_cfg.get("manipulate_critic_gradient", True)
        self.extra_loss_task = cagrad_cfg.get("extra_loss_task", False)
        self.c = cagrad_cfg.get("c", 0.4)
        use_fast_cagrad = cagrad_cfg.get("use_fast_cagrad", True)
        # Fast vmap(grad) critic path needs no retain_graph, so torch.compile stays enabled
        self._supports_torch_compile = (
            use_fast_cagrad
            and self.manipulate_critic_gradient
            and not self.manipulate_actor_gradient
            and not self.extra_loss_task
        )
        super().__init__(base_name, params)

        raw_model = getattr(self.model, '_orig_mod', self.model)
        a2c_net = getattr(raw_model.a2c_network, '_orig_mod', raw_model.a2c_network)
        self._critic_chain = (
            extract_critic_chain(a2c_net)
            if (self._supports_torch_compile and not self.is_rnn)
            else None
        )
        self._use_vmap_critic = self._critic_chain is not None
        self._vmap_critic_grad_fn = None
        if self._use_vmap_critic:
            self._vmap_critic_grad_fn = build_vmap_critic_grad_fn(
                self._critic_chain,
                curr_e_clip=self.e_clip,
                clip_value=self.clip_value,
                use_compile=self.use_torch_compile,
            )
        elif self._supports_torch_compile:
            # Fallback to retain_graph path if network doesn't expose a separate feedforward critic
            params.setdefault('config', {})['torch_compile'] = False
            self.use_torch_compile = False

        self._last_critic_batch = None
        self.num_global_updates = 0
        self.timestamped_folder = f"debug/cagrad/{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        if not os.path.exists(self.timestamped_folder):
            os.makedirs(self.timestamped_folder)

    def compute_loss(self, input_dict):
        out = super().compute_loss(input_dict)
        if self._use_vmap_critic:
            raw_model = getattr(self.model, '_orig_mod', self.model)
            obs_batch = self._preproc_obs(input_dict['obs'])
            task_indices = input_dict['task_indices']
            obs_norm = raw_model.norm_obs(obs_batch, task_indices, task_indices, update=False).detach()
            self._last_critic_batch = (obs_norm, input_dict['old_values'], input_dict['returns'])
        return out

    def backward(self, a_loss, c_loss, entropy, b_loss, task_indices):
        if self._use_vmap_critic:
            # Actor uses standard single backward (no retain_graph); critic uses single-pass vmap(grad)
            actor_loss = torch.mean(a_loss - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef)
            self.scaler.scale(actor_loss).backward()
            grad_scale = float(self.scaler.get_scale()) if self.mixed_precision else 1.0
            GTG_a, w_cpu_a = None, None
            obs_norm, old_values, returns = self._last_critic_batch
            GTG_c, w_cpu_c = vmap_cagrad_critic_backward(
                self._vmap_critic_grad_fn,
                self._critic_chain,
                obs_norm,
                old_values,
                returns,
                task_indices,
                self.num_tasks,
                c=self.c,
                grad_scale=grad_scale,
            )
        else:
            critic_parameters = []
            other_parameters = []
            for n, p in self.model.named_parameters():
                if 'critic' in n or 'value' in n:
                    critic_parameters.append(p)
                else:
                    other_parameters.append(p)

            if self.manipulate_actor_gradient:
                if self.extra_loss_task:
                    GTG_a, w_cpu_a = cagrad_backward(a_loss, [entropy, b_loss], task_indices, other_parameters, c=self.c)
                else:
                    GTG_a, w_cpu_a = cagrad_backward(a_loss - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef,
                         [], task_indices, other_parameters, c=self.c)
            else:
                torch.mean(a_loss - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef).backward()
                GTG_a, w_cpu_a = None, None

            if self.manipulate_critic_gradient:
                GTG_c, w_cpu_c = cagrad_backward(c_loss, [], task_indices, critic_parameters, c=self.c)
            else:
                torch.mean(c_loss).backward()
                GTG_c, w_cpu_c = None, None

        if self.num_global_updates % 2000 == 0:
            # save the conflict matrix in debug folder
            from matplotlib import pyplot as plt
            if GTG_a is not None:
                GTG_a = GTG_a
                GTG_a = GTG_a / np.matmul(np.diag(GTG_a)[:, None], np.diag(GTG_a)[None, :]) ** 0.5
                np.savetxt(os.path.join(self.timestamped_folder, f"GTG_a_{self.num_global_updates}.txt"), GTG_a)
                plt.imshow(GTG_a, vmin=-1, vmax=1)
                plt.colorbar()
                plt.savefig(os.path.join(self.timestamped_folder, f"GTG_a_{self.num_global_updates}.png"))
                plt.close()
            if GTG_c is not None:
                GTG_c = GTG_c
                GTG_c = GTG_c / np.matmul(np.diag(GTG_c)[:, None], np.diag(GTG_c)[None, :]) ** 0.5
                np.savetxt(os.path.join(self.timestamped_folder, f"GTG_c_{self.num_global_updates}.txt"), GTG_c)
                plt.imshow(GTG_c, vmin=-1, vmax=1)
                plt.colorbar()
                plt.savefig(os.path.join(self.timestamped_folder, f"GTG_c_{self.num_global_updates}.png"))
                plt.close()
        self.num_global_updates += 1


class FAMOA2CAgent(MTA2CAgent):
    def __init__(
        self,
        base_name,
        params,
    ):
        super().__init__(base_name, params)
        task_ids = torch.unique(self.vec_env.env.extras["task_indices"])
        self.n_tasks = len(task_ids)
        self.num_global_updates = 0

        self.g = params["config"]["famo"]["gamma"]
        self.w_lr = params["config"]["famo"]["w_lr"]
        self.eps = params["config"]["famo"]["epsilon"]
        self.norm_w_grad = params["config"]["famo"]["norm_w_grad"]
        self.save_debug_plots = params["config"]["famo"].get("save_debug_plots", False)

        self.min_losses = torch.zeros(self.n_tasks, device=self.ppo_device)
        self.prev_loss = torch.zeros(self.n_tasks, device=self.ppo_device)
        self.w = torch.tensor([0.0] * self.n_tasks, device=self.ppo_device, requires_grad=True)
        self.w_opt = torch.optim.Adam([self.w], lr=self.w_lr, weight_decay=self.g)

        self.debug_save_folder = f"debug/famo/{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        if self.save_debug_plots and not os.path.exists(self.debug_save_folder):
            os.makedirs(self.debug_save_folder)

    def set_min_losses(self, losses):
        self.min_losses = losses.detach()

    def get_weighted_loss(self, losses):
        with torch.no_grad():
            losses_det = losses.detach()
            self.delta = (self.prev_loss - self.min_losses + self.eps).log() - \
                         (losses_det     - self.min_losses + self.eps).log()
            self.prev_loss = losses_det
            z = F.softmax(self.w, -1)

        D = losses - self.min_losses + self.eps
        c = (z / D).sum().detach()
        loss = (D.log() * z / c).sum()

        if self.save_debug_plots and self.num_global_updates % 2000 == 0:
            from matplotlib import pyplot as plt
            for name, vals in (("weights", z), ("logits", self.w), ("losses", D), ("delta", self.delta)):
                plt.bar(range(self.n_tasks), vals.detach().cpu().numpy())
                plt.savefig(os.path.join(self.debug_save_folder, f"{name}_{self.num_global_updates}.png"))
                plt.close()
        return loss
    
    def update(self):
        with torch.no_grad():
            z = F.softmax(self.w, -1)
            d = z * (self.delta - (z * self.delta).sum())
            if self.norm_w_grad:
                self.w.grad = d / torch.norm(d).clamp(min=1e-8)
            else:
                self.w.grad = d
        self.w_opt.step()
        self.w_opt.zero_grad(set_to_none=True)

        self.num_global_updates += 1

    def backward(
        self,
        a_loss: torch.Tensor,
        c_loss: torch.Tensor,
        entropy: torch.Tensor,
        b_loss: torch.Tensor,
        task_indices: torch.Tensor,
    ):
        # Vectorized per-task critic loss mean via scatter_add_ (zero GPU-CPU syncs)
        tids_long = task_indices.to(torch.long).view(-1)
        c_loss_f = c_loss.float().view(-1)
        counts = torch.zeros(self.n_tasks, dtype=c_loss_f.dtype, device=c_loss_f.device)
        counts.scatter_add_(0, tids_long, torch.ones_like(c_loss_f))
        sums = torch.zeros(self.n_tasks, dtype=c_loss_f.dtype, device=c_loss_f.device)
        sums.scatter_add_(0, tids_long, c_loss_f)
        c_losses = (sums / counts.clamp(min=1.0)) * (0.5 * self.critic_coef)
        weighted_c_loss = self.get_weighted_loss(losses=c_losses)

        # Single combined backward (supports both separate=True and separate=False trunks).
        actor_loss = (a_loss - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef).mean()
        self.scaler.scale(actor_loss + weighted_c_loss).backward()

    def calc_gradients(self, input_dict):
        super().calc_gradients(input_dict)

        # task_indices = input_dict['task_indices']
        # tids = torch.unique(task_indices)
        # with torch.no_grad():
        #     _, _, (a_loss, c_loss, entropy, b_loss) = self.compute_loss(input_dict)
        #     c_losses = []
        #     for tid in tids:
        #         mask = task_indices == tid
        #         c_losses.append(c_loss[mask].mean())

        self.update()  # torch.stack(c_losses))