import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from rl_games.algos_torch import model_builder, torch_ext
from rl_games.common import vecenv
from rl_games.common.a2c_common import print_statistics
from rl_games.interfaces.base_algorithm import BaseAlgorithm

from isaacgymenvs.learning.mt_models import PerTaskRewardNormalizer
from isaacgymenvs.learning.replay.nstep_replay import NStepReplay
from isaacgymenvs.learning.replay.simple_replay import ReplayBuffer


class MTFastTD3Agent(BaseAlgorithm):
    """Multi-task (and single-task) FastTD3 agent with vectorized normalizers and torch.compile."""

    def __init__(self, base_name, params):
        self.config = config = params['config']
        print(config)

        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")

        # Network builder & environment setup
        self.network = model_builder.ModelBuilder().load(params)
        self.config['network'] = self.network
        self.algo_observer = config['features']['observer']

        self.env_config = config.get('env_config', {})
        self.num_actors = config.get('num_actors', 1)
        self.env_name = config['env_name']
        print("Env name:", self.env_name)

        self.env_info = config.get('env_info')
        if self.env_info is None:
            self.vec_env = vecenv.create_vec_env(self.env_name, self.num_actors, **self.env_config)
            self.env_info = self.vec_env.get_env_info()
        else:
            self.vec_env = None

        self._device = config.get('device', 'cuda:0')
        self.ppo_device = self._device  # kept for rl_games / IsaacGym observer compatibility
        print('Env info:\n', self.env_info)

        self.observation_space = self.env_info['observation_space']
        self.obs_shape = self.observation_space.shape
        self.num_agents = self.env_info.get('agents', 1)
        action_space = self.env_info['action_space']
        self.actions_num = action_space.shape[0]
        self.action_range = [float(action_space.low.min()), float(action_space.high.max())]

        # Training hyperparameters
        self.name = base_name
        self.max_epochs = config.get('max_epochs', -1)
        self.max_frames = config.get('max_frames', -1)
        self.horizon = config["horizon"]
        self.num_warmup_steps = config["num_warmup_steps"]
        self.gamma = config["gamma"]
        self.critic_tau = float(config["critic_tau"])
        self.batch_size = config["batch_size"]
        self.replay_buffer_size = config["replay_buffer_size"]
        self.gradient_steps_per_itr = config["gradient_steps_per_itr"]
        self.nstep = config.get("nstep", 1)
        self.actor_update_freq = config["actor_update_freq"]
        self.policy_noise = config["policy_noise"]
        self.noise_clip = config["noise_clip"]
        self.use_cdq = config.get("use_cdq", True)
        self.use_grad_norm = config.get("use_grad_norm", False)
        self.grad_norm = config.get("grad_norm", 0.5)
        self.disable_bootstrap = config.get("disable_bootstrap", False)
        self.normalize_input = config.get("normalize_input", False)
        self.normalize_reward = config.get("normalize_reward", False)

        self.save_best_after = config.get('save_best_after', 500)
        self.save_freq = config.get('save_frequency', 0)
        self.print_stats = config.get('print_stats', True)
        self.evaluation_interval = config.get("evaluation_interval", config.get("eval_interval", 1000))
        self.log_interval = int(config.get("log_interval", 50 if self.horizon == 1 else 1))

        amp = config.get("amp", False)
        amp_dtype = config.get("amp_dtype", "bf16")
        self.amp_enabled = amp and torch.cuda.is_available()
        self.amp_device_type = "cuda" if torch.cuda.is_available() else "cpu"
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
        self.scaler = GradScaler(enabled=self.amp_enabled and self.amp_dtype == torch.float16)

        env_obj = getattr(self.vec_env, "env", None)
        self.max_env_steps = config.get("max_env_steps", getattr(env_obj, "max_episode_length", 1000))

        self.num_frames_per_epoch = self.num_actors * self.horizon
        self.num_updates = 0
        self.frame = 0
        self.epoch_num = 0
        self.last_mean_rewards = -1e9
        self.obs = None
        self.dones = None
        self.is_tensor_obses = False

        self.games_to_track = config.get('games_to_track', 100)
        self.game_rewards = torch_ext.AverageMeter(1, self.games_to_track).to(self._device)
        self.game_lengths = torch_ext.AverageMeter(1, self.games_to_track).to(self._device)

        # Experiment directories & logging (initialize observer before SummaryWriter for WandB sync)
        full_experiment_name = config.get('full_experiment_name', None)
        if full_experiment_name:
            print(f'Exact experiment name requested from command line: {full_experiment_name}')
            self.experiment_name = full_experiment_name
        else:
            self.experiment_name = config['name'] + datetime.now().strftime("_%d-%H-%M-%S")
        self.train_dir = config.get('train_dir', 'runs')
        self.experiment_dir = os.path.join(self.train_dir, self.experiment_name)
        self.nn_dir = os.path.join(self.experiment_dir, 'nn')
        self.summaries_dir = os.path.join(self.experiment_dir, 'summaries')
        os.makedirs(self.nn_dir, exist_ok=True)
        os.makedirs(self.summaries_dir, exist_ok=True)

        if self.algo_observer is not None:
            self.algo_observer.before_init(base_name, self.config, self.experiment_name)
        self.writer = SummaryWriter(self.summaries_dir)
        print("Run Directory:", self.experiment_dir)

        # Multi-task metadata (optional: falls back cleanly for single-task envs)
        extras = getattr(env_obj, "extras", {}) or {}
        self.all_task_indices = extras.get("task_indices", None)
        self.ordered_task_names = extras.get("ordered_task_names", None)
        self.num_tasks = int(torch.unique(self.all_task_indices).shape[0]) if self.all_task_indices is not None else 0

        learn_task_embedding = config.get('learn_task_embedding', False) and self.num_tasks > 0
        self.task_embedding_dim = config['task_embedding_dim'] if learn_task_embedding else self.num_tasks

        # Build model, optimizers, schedulers, and normalizers
        net_config = {
            'action_shape': action_space.shape,
            'input_shape': torch_ext.shape_whc_to_cwh(self.obs_shape),
            'num_envs': self.num_actors,
            'device': self._device,
            'normalize_input': self.normalize_input,
            'learn_task_embedding': learn_task_embedding,
            'task_embedding_dim': self.task_embedding_dim,
        }
        if self.all_task_indices is not None:
            net_config['task_indices'] = self.all_task_indices

        self.model = self.network.build(net_config).to(self._device)
        print("Number of Agents", self.num_actors, "Batch Size", self.batch_size)

        if self.normalize_reward and self.num_tasks > 0:
            self.reward_normalizer = PerTaskRewardNormalizer(
                self.num_tasks, self.gamma, device=self._device, num_envs=self.num_actors
            ).to(self._device)
        else:
            self.reward_normalizer = None

        use_fused = str(self._device).startswith("cuda")
        self._actor_params = list(self.model.td3_network.actor.parameters())
        self._critic_params = list(self.model.td3_network.critic.parameters())
        self._critic_param_data = [p.data for p in self._critic_params]
        self._critic_target_param_data = [p.data for p in self.model.td3_network.critic_target.parameters()]

        self.actor_optimizer = torch.optim.AdamW(
            self._actor_params,
            lr=float(config['actor_lr']),
            betas=config.get("actor_betas", [0.9, 0.999]),
            weight_decay=config.get("weight_decay", 0.0),
            fused=use_fused,
        )
        self.critic_optimizer = torch.optim.AdamW(
            self._critic_params,
            lr=float(config["critic_lr"]),
            betas=config.get("critic_betas", [0.9, 0.999]),
            weight_decay=config.get("weight_decay", 0.0),
            fused=use_fused,
        )

        t_max = max(1, int(self.max_epochs))
        self.critic_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.critic_optimizer,
            T_max=t_max,
            eta_min=float(config.get('critic_learning_rate_end', config['critic_lr'])),
        )
        self.actor_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.actor_optimizer,
            T_max=t_max,
            eta_min=float(config.get('actor_learning_rate_end', config['actor_lr'])),
        )

        # Replay buffers & preallocated trajectory staging buffers
        obs_dim = self.observation_space.shape[0]
        action_dim = action_space.shape[0]
        self.n_step_buffer = NStepReplay(
            obs_dim, action_dim, self.num_actors, self.nstep, device=self._device, gamma=self.gamma
        )
        self.replay_buffer = ReplayBuffer(self.replay_buffer_size, obs_dim, action_dim, self._device)
        self._traj_bufs = None
        self._traj_horizon = -1

        # torch.compile setup
        self.use_torch_compile = bool(config.get("use_torch_compile", True)) and use_fused
        compile_mode = config.get("compile_mode", None)
        if self.use_torch_compile:
            kw = {"mode": compile_mode} if compile_mode is not None else {}
            self._critic_loss_fn = torch.compile(self._compute_critic_loss, **kw)
            self._actor_loss_fn = torch.compile(self._compute_actor_loss, **kw)
            self._explore_fn = torch.compile(self._explore_step)
            self._eval_act_fn = torch.compile(self._eval_act_step)
            self._preproc_batch_fn = torch.compile(self._preproc_obs_readonly)
            if self.reward_normalizer is not None:
                self._rew_norm_update_fn = torch.compile(self.reward_normalizer.update_stats)
                self._rew_norm_scale_fn = torch.compile(self.reward_normalizer.forward)
        else:
            self._critic_loss_fn = self._compute_critic_loss
            self._actor_loss_fn = self._compute_actor_loss
            self._explore_fn = self._explore_step
            self._eval_act_fn = self._eval_act_step
            self._preproc_batch_fn = self._preproc_obs_readonly
            if self.reward_normalizer is not None:
                self._rew_norm_update_fn = self.reward_normalizer.update_stats
                self._rew_norm_scale_fn = self.reward_normalizer.forward

    # ------------------------------------------------------------------
    # BaseAlgorithm interface & checkpointing
    # ------------------------------------------------------------------

    @property
    def device(self):
        return self._device

    def init_tensors(self):
        batch_size = self.num_agents * self.num_actors
        self.current_rewards = torch.zeros(batch_size, dtype=torch.float32, device=self._device)
        self.current_lengths = torch.zeros(batch_size, dtype=torch.long, device=self._device)
        self.dones = None

    def set_eval(self):
        self.model.eval()

    def set_train(self):
        self.model.train()

    def clear_stats(self):
        self.game_rewards.clear()
        self.game_lengths.clear()
        self.last_mean_rewards = -1e9
        self.algo_observer.after_clear_stats()

    def get_param(self, param_name):
        pass

    def set_param(self, param_name, param_value):
        pass

    def get_weights(self):
        state = {
            'actor': self.model.td3_network.actor.state_dict(),
            'critic': self.model.td3_network.critic.state_dict(),
            'critic_target': self.model.td3_network.critic_target.state_dict(),
        }
        if self.normalize_input:
            if hasattr(self.model, 'running_mean_stds'):
                state['running_mean_stds'] = self.model.running_mean_stds.state_dict()
            elif hasattr(self.model, 'running_mean_std'):
                state['running_mean_std'] = self.model.running_mean_std.state_dict()
        if self.reward_normalizer is not None:
            state['reward_normalizer'] = self.reward_normalizer.state_dict()
        return state

    def set_weights(self, weights):
        self.model.td3_network.actor.load_state_dict(weights['actor'])
        self.model.td3_network.critic.load_state_dict(weights['critic'])
        self.model.td3_network.critic_target.load_state_dict(weights['critic_target'])

        if self.normalize_input:
            if 'running_mean_stds' in weights and hasattr(self.model, 'running_mean_stds'):
                self.model.running_mean_stds.load_state_dict(weights['running_mean_stds'])
            elif 'running_mean_std' in weights and hasattr(self.model, 'running_mean_std'):
                self.model.running_mean_std.load_state_dict(weights['running_mean_std'])
        if self.reward_normalizer is not None and 'reward_normalizer' in weights:
            self.reward_normalizer.load_state_dict(weights['reward_normalizer'])

    def get_full_state_weights(self):
        state = self.get_weights()
        state['epoch'] = self.epoch_num
        state['frame'] = self.frame
        state['actor_optimizer'] = self.actor_optimizer.state_dict()
        state['critic_optimizer'] = self.critic_optimizer.state_dict()
        state['actor_scheduler'] = self.actor_scheduler.state_dict()
        state['critic_scheduler'] = self.critic_scheduler.state_dict()
        return state

    def set_full_state_weights(self, weights, set_epoch=True):
        self.set_weights(weights)
        if set_epoch:
            self.epoch_num = weights['epoch']
            self.frame = weights['frame']
        self.actor_optimizer.load_state_dict(weights['actor_optimizer'])
        self.critic_optimizer.load_state_dict(weights['critic_optimizer'])
        if 'actor_scheduler' in weights:
            self.actor_scheduler.load_state_dict(weights['actor_scheduler'])
        if 'critic_scheduler' in weights:
            self.critic_scheduler.load_state_dict(weights['critic_scheduler'])
        self.last_mean_rewards = weights.get('last_mean_rewards', -1e9)
        if self.vec_env is not None and weights.get('env_state') is not None:
            self.vec_env.set_env_state(weights['env_state'])

    def save(self, fn):
        torch_ext.save_checkpoint(fn, self.get_full_state_weights())

    def restore(self, fn, set_epoch=True):
        print("TD3 restore")
        self.set_full_state_weights(torch_ext.load_checkpoint(fn), set_epoch=set_epoch)

    # ------------------------------------------------------------------
    # Observation / environment helpers
    # ------------------------------------------------------------------

    def _to_obs_tensor(self, obs):
        if isinstance(obs, dict):
            obs = obs['obs']
        if isinstance(obs, torch.Tensor):
            self.is_tensor_obses = True
            return obs
        dtype = torch.uint8 if self.observation_space.dtype == np.uint8 else torch.float32
        return torch.as_tensor(obs, dtype=dtype, device=self._device)

    def _preproc_obs_readonly(self, obs, task_indices=None):
        if self.num_tasks > 0:
            if task_indices is None:
                task_indices = torch.argmax(obs[..., -self.num_tasks:], dim=1)
            return self.model.norm_obs(obs, task_indices, update=False)
        return self.model.norm_obs(obs, update=False)

    def preproc_obs(self, obs, update: bool = True, task_indices=None):
        if isinstance(obs, dict):
            obs = obs['obs']
        if self.num_tasks > 0:
            if task_indices is None:
                task_indices = torch.argmax(obs[..., -self.num_tasks:], dim=1)
            if not update:
                return self._preproc_batch_fn(obs, task_indices)
            return self.model.norm_obs(obs, task_indices, update=True)
        if not update:
            return self._preproc_batch_fn(obs, None)
        return self.model.norm_obs(obs, update=True)

    def _explore_step(self, obs, dones, task_indices=None):
        action = self.model.td3_network.actor.explore(obs, dones, task_indices=task_indices)
        return action.clamp(self.action_range[0], self.action_range[1])

    def _eval_act_step(self, obs, task_indices=None):
        action = self.model.td3_network.actor(obs, task_indices)
        return action.clamp(self.action_range[0], self.action_range[1])

    def act(self, obs):
        obs = self.preproc_obs(obs, update=True, task_indices=self.all_task_indices)
        return self._explore_fn(obs, self.dones, self.all_task_indices)

    def env_reset(self):
        with torch.no_grad():
            return self._to_obs_tensor(self.vec_env.reset())

    def env_step(self, actions, update_reward_stats: bool = True):
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()
        obs, rewards, dones, infos = self.vec_env.step(actions)

        obs_t = self._to_obs_tensor(obs)
        rewards_t = rewards.to(self._device) if isinstance(rewards, torch.Tensor) else torch.from_numpy(rewards).to(self._device)
        dones_t = dones.to(self._device) if isinstance(dones, torch.Tensor) else torch.from_numpy(dones).to(self._device)

        if update_reward_stats and self.reward_normalizer is not None:
            self._rew_norm_update_fn(rewards_t.squeeze(-1), dones_t, self.all_task_indices)

        return obs_t, rewards_t, dones_t, infos

    # ------------------------------------------------------------------
    # FastTD3 critic / actor / target updates
    # ------------------------------------------------------------------

    def _compute_critic_loss(
        self, obs, action, reward, next_obs, done, truncation, effective_n_steps, task_indices=None
    ):
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            with torch.no_grad():
                clipped_noise = torch.randn_like(action).mul_(self.policy_noise).clamp_(
                    -self.noise_clip, self.noise_clip
                )
                next_action = (self.model.td3_network.actor(next_obs, task_indices) + clipped_noise).clamp(
                    self.action_range[0], self.action_range[1]
                )

                done_b = done.bool()
                bootstrap = (~done_b).float() if self.disable_bootstrap else (truncation.bool() | ~done_b).float()
                discount = self.gamma ** effective_n_steps

                qf1_proj, qf2_proj = self.model.td3_network.critic_target.projection(
                    next_obs,
                    next_action,
                    reward.squeeze(-1),
                    bootstrap.squeeze(-1),
                    discount.squeeze(-1),
                    task_indices=task_indices,
                )
                qf1_val = self.model.td3_network.critic_target.get_value(qf1_proj)
                qf2_val = self.model.td3_network.critic_target.get_value(qf2_proj)

                if self.use_cdq:
                    qf_tgt = torch.where(qf1_val.unsqueeze(1) < qf2_val.unsqueeze(1), qf1_proj, qf2_proj)
                    qf1_tgt = qf2_tgt = qf_tgt
                else:
                    qf1_tgt, qf2_tgt = qf1_proj, qf2_proj

            qf1, qf2 = self.model.td3_network.critic(obs, action, task_indices)
            qf1_loss = -torch.sum(qf1_tgt * F.log_softmax(qf1, dim=1), dim=1).mean()
            qf2_loss = -torch.sum(qf2_tgt * F.log_softmax(qf2, dim=1), dim=1).mean()
            qf_loss = qf1_loss + qf2_loss

        return qf_loss, qf1_loss.detach(), qf2_loss.detach()

    def update_critic(self, obs, action, reward, next_obs, done, truncation, effective_n_steps, task_indices=None):
        qf_loss, qf1_loss, qf2_loss = self._critic_loss_fn(
            obs, action, reward, next_obs, done, truncation, effective_n_steps, task_indices
        )

        self.critic_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(qf_loss).backward()
        self.scaler.unscale_(self.critic_optimizer)

        if self.use_grad_norm:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self._critic_params,
                max_norm=self.grad_norm if self.grad_norm > 0 else float("inf"),
            )
        else:
            critic_grad_norm = torch.zeros((), device=self._device)

        self.scaler.step(self.critic_optimizer)
        self.scaler.update()

        return qf_loss.detach(), qf1_loss, qf2_loss, critic_grad_norm.detach()

    def _compute_actor_loss(self, obs, task_indices=None):
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            action = self.model.td3_network.actor(obs, task_indices)
            qf1, qf2 = self.model.td3_network.critic(obs, action, task_indices)
            qf1_value = self.model.td3_network.critic.get_value(F.softmax(qf1, dim=1))
            qf2_value = self.model.td3_network.critic.get_value(F.softmax(qf2, dim=1))
            qf_value = torch.minimum(qf1_value, qf2_value) if self.use_cdq else 0.5 * (qf1_value + qf2_value)
            return -qf_value.mean()

    def update_actor(self, obs, task_indices=None):
        # Freeze critic params during actor backward so AOTAutograd prunes unused dW_critic GEMMs
        for p in self._critic_params:
            p.requires_grad_(False)
        try:
            actor_loss = self._actor_loss_fn(obs, task_indices)
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(actor_loss).backward()
        finally:
            for p in self._critic_params:
                p.requires_grad_(True)

        self.scaler.unscale_(self.actor_optimizer)
        if self.use_grad_norm:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                self._actor_params,
                max_norm=self.grad_norm if self.grad_norm > 0 else float("inf"),
            )
        else:
            actor_grad_norm = torch.zeros((), device=self._device)

        self.scaler.step(self.actor_optimizer)
        self.scaler.update()
        return actor_loss.detach(), actor_grad_norm.detach()

    @torch.no_grad()
    def soft_update_params(self, net, target_net, tau):
        if net is self.model.td3_network.critic and target_net is self.model.td3_network.critic_target:
            torch._foreach_lerp_(self._critic_target_param_data, self._critic_param_data, tau)
        else:
            src_ps = [p.data for p in net.parameters()]
            tgt_ps = [p.data for p in target_net.parameters()]
            torch._foreach_lerp_(tgt_ps, src_ps, tau)

    def update(self, epoch_num, gradient_step):
        obs, action, raw_reward, next_obs, done, effective_n_steps, truncation = (
            self.replay_buffer.sample_batch(self.batch_size, return_truncations=True)
        )
        task_indices = torch.argmax(obs[..., -self.num_tasks:], dim=1) if self.num_tasks > 0 else None

        if self.reward_normalizer is not None:
            reward = self._rew_norm_scale_fn(raw_reward.squeeze(-1), task_indices)
        else:
            reward = raw_reward.squeeze(-1)

        # Normalize replay batches without mutating online observation stats
        obs = self.preproc_obs(obs, update=False, task_indices=task_indices)
        next_obs = self.preproc_obs(next_obs, update=False, task_indices=task_indices)

        _, critic1_loss, critic2_loss, critic_grad_norm = self.update_critic(
            obs, action, reward, next_obs, done, truncation, effective_n_steps, task_indices=task_indices
        )

        if (self.num_updates + gradient_step + 1) % self.actor_update_freq == 0:
            actor_loss, actor_grad_norm = self.update_actor(obs, task_indices=task_indices)
        else:
            actor_loss = actor_grad_norm = None

        self.soft_update_params(
            self.model.td3_network.critic, self.model.td3_network.critic_target, self.critic_tau
        )
        return actor_loss, critic1_loss, critic2_loss, critic_grad_norm, actor_grad_norm

    # ------------------------------------------------------------------
    # Rollout, evaluation, and training loop
    # ------------------------------------------------------------------

    def _compute_per_task_metrics(self, success_flags: torch.Tensor, episode_rewards: torch.Tensor = None, prefix: str = "train"):
        """Vectorized per-task success/reward aggregation via scatter_add_ + a single D2H transfer."""
        if self.all_task_indices is None or self.ordered_task_names is None or self.num_tasks == 0:
            return {}

        tids = self.all_task_indices.to(torch.long).view(-1)
        T = self.num_tasks
        suc_f = success_flags.float().view(-1)
        counts = torch.zeros(T, dtype=torch.float32, device=tids.device)
        counts.scatter_add_(0, tids, torch.ones_like(suc_f))
        suc_sums = torch.zeros(T, dtype=torch.float32, device=tids.device)
        suc_sums.scatter_add_(0, tids, suc_f)
        task_suc = suc_sums / counts.clamp(min=1.0)
        overall_suc = suc_f.mean()

        if episode_rewards is not None:
            rew_f = episode_rewards.float().view(-1)
            rew_sums = torch.zeros(T, dtype=torch.float32, device=tids.device)
            rew_sums.scatter_add_(0, tids, rew_f)
            task_rew = rew_sums / counts.clamp(min=1.0)
            overall_rew = rew_f.mean()
            packed = torch.cat([counts, task_suc, task_rew, overall_suc.unsqueeze(0), overall_rew.unsqueeze(0)]).tolist()
            c_list, s_list, r_list = packed[:T], packed[T:2 * T], packed[2 * T:3 * T]
            overall_s_val, overall_r_val = packed[3 * T], packed[3 * T + 1]
        else:
            packed = torch.cat([counts, task_suc, overall_suc.unsqueeze(0)]).tolist()
            c_list, s_list, r_list = packed[:T], packed[T:2 * T], None
            overall_s_val, overall_r_val = packed[2 * T], None

        metrics = {}
        for tid in range(T):
            if c_list[tid] > 0:
                task_name = self.ordered_task_names[tid]
                metrics[f'{prefix}/{task_name}/success_rate'] = s_list[tid]
                if r_list is not None:
                    metrics[f'{prefix}/{task_name}/avg_reward'] = r_list[tid]
        metrics[f'{prefix}/overall_success_rate'] = overall_s_val
        if overall_r_val is not None:
            metrics[f'{prefix}/overall_avg_reward'] = overall_r_val
        return metrics

    def evaluate(self):
        """Deterministic evaluation across all parallel envs without mutating normalizer stats."""
        print("\n--- Starting Evaluation ---")
        eval_env = self.vec_env.env
        eval_env.reset_idx(torch.arange(self.num_actors, device=self._device))
        eval_env.compute_observations()
        obs = self.env_reset()

        if hasattr(eval_env, 'cumulatives'):
            eval_env.cumulatives['reward'][:] = 0
            eval_env.cumulatives['success'][:] = 0

        episode_rewards = torch.zeros(self.num_actors, device=self._device)
        episode_successes = torch.zeros(self.num_actors, dtype=torch.bool, device=self._device)
        done_masks = torch.zeros(self.num_actors, dtype=torch.bool, device=self._device)

        for _ in range(eval_env.max_episode_length):
            with torch.no_grad():
                with autocast(
                    device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
                ):
                    norm_obs = self.preproc_obs(obs, update=False, task_indices=self.all_task_indices)
                    actions = self._eval_act_fn(norm_obs, self.all_task_indices)
                next_obs, rewards, dones, infos = self.env_step(actions.float(), update_reward_stats=False)

            active = ~done_masks
            episode_rewards = torch.where(active, episode_rewards + rewards.squeeze(-1), episode_rewards)
            if hasattr(eval_env, 'success_buf'):
                episode_successes = episode_successes | (active & eval_env.success_buf.bool())
            elif 'episode' in infos and 'success' in infos['episode']:
                episode_successes = episode_successes | (active & infos['episode']['success'].bool())

            done_masks = done_masks | dones.bool()
            obs = next_obs
            if done_masks.all():
                break

        print("--- Evaluation Summary ---")
        eval_metrics = self._compute_per_task_metrics(
            episode_successes, episode_rewards=episode_rewards, prefix="eval"
        )
        if self.ordered_task_names is not None:
            for task_name in self.ordered_task_names:
                s_key = f'eval/{task_name}/success_rate'
                if s_key in eval_metrics:
                    print(
                        f"Task: {task_name:<25} | Avg Success Rate: {eval_metrics[s_key]:.4f} "
                        f"| Avg Reward: {eval_metrics[f'eval/{task_name}/avg_reward']:.4f}"
                    )

        overall_avg_success = eval_metrics.get('eval/overall_success_rate', episode_successes.float().mean().item())
        overall_avg_reward = eval_metrics.get('eval/overall_avg_reward', episode_rewards.mean().item())
        eval_metrics['eval/overall_success_rate'] = overall_avg_success
        eval_metrics['eval/overall_avg_reward'] = overall_avg_reward
        print(f"\nOverall Average Success Rate: {overall_avg_success:.4f}\n")
        print(f"Overall Average Reward: {overall_avg_reward:.4f}\n")
        print("\n--- Evaluation Complete ---\n")
        return eval_metrics

    def _get_traj_buffers(self, horizon: int):
        if self._traj_bufs is None or self._traj_horizon != horizon:
            obs_dim = self.observation_space.shape[0]
            action_dim = self.actions_num
            self._traj_bufs = (
                torch.empty((self.num_actors, horizon, obs_dim), device=self._device),
                torch.empty((self.num_actors, horizon, action_dim), device=self._device),
                torch.empty((self.num_actors, horizon, 1), device=self._device),
                torch.empty((self.num_actors, horizon, obs_dim), device=self._device),
                torch.empty((self.num_actors, horizon, 1), dtype=torch.bool, device=self._device),
                torch.empty((self.num_actors, horizon, 1), dtype=torch.bool, device=self._device),
            )
            self._traj_horizon = horizon
        return self._traj_bufs

    def play_steps(self, horizon, random_exploration):
        total_time_start = time.time()
        step_time = 0.0
        actor_losses, critic1_losses, critic2_losses = [], [], []
        critic_grad_norms, actor_grad_norms = [], []
        train_metrics, eval_metrics = {}, {}

        traj_obs, traj_actions, traj_rewards, traj_next_obs, traj_dones, traj_truncs = (
            self._get_traj_buffers(horizon)
        )

        obs = self.obs
        last_episode_success = None

        for s in range(horizon):
            with torch.no_grad():
                if random_exploration:
                    print(f"Warmup Step: {s}")
                    action = torch.rand((self.num_actors, self.actions_num), device=self._device) * 2.0 - 1.0
                    if self.normalize_input and self.model.training:
                        self.preproc_obs(obs, update=True, task_indices=self.all_task_indices)
                else:
                    with autocast(
                        device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
                    ):
                        action = self.act(obs)
                    action = action.float()

                # Step environment OUTSIDE autocast so physics/obs/reward run in native float32
                step_start = time.time()
                next_obs, rewards, dones, infos = self.env_step(action, update_reward_stats=True)
                step_time += time.time() - step_start

            self.dones = dones
            if 'episode' in infos and 'success' in infos['episode']:
                last_episode_success = infos['episode']['success']

            self.current_rewards += rewards
            self.current_lengths += 1

            dones_bool = dones.bool()
            if 'time_outs' in infos:
                truncs_bool = infos['time_outs'].to(self._device).bool()
            else:
                truncs_bool = (self.current_lengths >= self.max_env_steps) & dones_bool

            if 'episode' in infos or not hasattr(self.vec_env.env, 'cumulatives'):
                done_indices = dones.nonzero(as_tuple=False)[::self.num_agents]
                if done_indices.numel() > 0:
                    self.game_rewards.update(self.current_rewards[done_indices])
                    self.game_lengths.update(self.current_lengths[done_indices])
                self.algo_observer.process_infos(infos, done_indices)

            not_dones = (~dones_bool).float()
            self.current_rewards.mul_(not_dones)
            self.current_lengths.mul_(not_dones.long())

            traj_obs[:, s] = obs
            traj_actions[:, s] = action
            traj_rewards[:, s, 0] = rewards
            traj_next_obs[:, s] = next_obs
            traj_dones[:, s, 0] = dones_bool
            traj_truncs[:, s, 0] = truncs_bool

            obs = next_obs

        self.obs = obs

        data = self.n_step_buffer.add_to_buffer(
            traj_obs, traj_actions, traj_rewards, traj_next_obs, traj_dones, truncations=traj_truncs
        )
        self.replay_buffer.add_to_buffer(data)

        if not random_exploration:
            self.set_train()
            update_time_start = time.time()
            for gradient_step in range(self.gradient_steps_per_itr):
                actor_loss, c1_loss, c2_loss, c_gnorm, a_gnorm = self.update(self.epoch_num, gradient_step)
                if actor_loss is not None:
                    actor_losses.append(actor_loss)
                    actor_grad_norms.append(a_gnorm)
            self.num_updates += self.gradient_steps_per_itr
            update_time = time.time() - update_time_start

            critic1_losses.append(c1_loss)
            critic2_losses.append(c2_loss)
            critic_grad_norms.append(c_gnorm)
        else:
            update_time = 0.0

        total_time = time.time() - total_time_start
        play_time = max(1e-9, total_time - update_time)

        if last_episode_success is not None:
            train_metrics = self._compute_per_task_metrics(last_episode_success, prefix="train")

        if self.evaluation_interval > 0 and self.epoch_num % self.evaluation_interval == 0:
            self.set_eval()
            eval_metrics = self.evaluate()
            self.vec_env.env.reset_idx(torch.arange(self.num_actors, device=self._device))
            self.vec_env.env.compute_observations()
            self.obs = self.env_reset()
            self.dones = None
            self.current_rewards.zero_()
            self.current_lengths.zero_()
            self.n_step_buffer.reset()
            if self.reward_normalizer is not None:
                self.reward_normalizer.reset_returns()
            self.set_train()

        return (
            step_time, play_time, update_time, total_time,
            actor_losses, critic1_losses, critic2_losses,
            critic_grad_norms, actor_grad_norms, train_metrics, eval_metrics,
        )

    def train_epoch(self):
        if self.epoch_num == 1:
            return self.play_steps(self.num_warmup_steps, True)
        return self.play_steps(self.horizon, False)

    def _log_epoch_stats(
        self, step_time, play_time, update_time, epoch_total_time,
        actor_losses, critic1_losses, critic2_losses,
        critic_grad_norms, actor_grad_norms, train_metrics, eval_metrics, total_time=0.0,
    ):
        is_log_step = (
            (self.epoch_num % self.log_interval == 0)
            or bool(train_metrics)
            or bool(eval_metrics)
            or (self.max_epochs != -1 and self.epoch_num >= self.max_epochs)
            or (self.max_frames != -1 and self.frame >= self.max_frames)
        )
        if not is_log_step:
            return

        curr_frames = self.num_frames_per_epoch
        print_statistics(
            self.print_stats, curr_frames, step_time, play_time, epoch_total_time,
            self.epoch_num, self.max_epochs, self.frame, self.max_frames,
        )

        self.writer.add_scalar('performance/step_inference_rl_update_fps', curr_frames / max(epoch_total_time, 1e-9), self.frame)
        self.writer.add_scalar('performance/step_inference_fps', curr_frames / max(play_time, 1e-9), self.frame)
        self.writer.add_scalar('performance/step_fps', curr_frames / max(step_time, 1e-9), self.frame)
        self.writer.add_scalar('performance/rl_update_time', update_time, self.frame)
        self.writer.add_scalar('performance/step_inference_time', play_time, self.frame)
        self.writer.add_scalar('performance/step_time', step_time, self.frame)

        if self.epoch_num > 1:
            loss_keys, loss_tensors = [], []
            if actor_losses:
                loss_keys.append('losses/a_loss')
                loss_tensors.append(torch_ext.mean_list(actor_losses))
            if critic1_losses:
                loss_keys.append('losses/c1_loss')
                loss_tensors.append(torch_ext.mean_list(critic1_losses))
            if critic2_losses:
                loss_keys.append('losses/c2_loss')
                loss_tensors.append(torch_ext.mean_list(critic2_losses))
            if loss_tensors:
                vals = torch.stack([t.float().reshape(()) for t in loss_tensors]).tolist()
                for k, v in zip(loss_keys, vals):
                    self.writer.add_scalar(k, v, self.frame)

            for key, value in train_metrics.items():
                self.writer.add_scalar(key, value, self.frame)
            for key, value in eval_metrics.items():
                self.writer.add_scalar(key, value, self.frame)

        self.writer.add_scalar('info/epochs', self.epoch_num, self.frame)
        self.algo_observer.after_print_stats(self.frame, self.epoch_num, total_time)

    def train(self):
        self.init_tensors()
        self.algo_observer.after_init(self)
        total_time = 0.0
        self.obs = self.env_reset()

        while True:
            self.epoch_num += 1
            (
                step_time, play_time, update_time, epoch_total_time,
                actor_losses, critic1_losses, critic2_losses,
                critic_grad_norms, actor_grad_norms, train_metrics, eval_metrics,
            ) = self.train_epoch()

            if self.epoch_num > 1:
                self.actor_scheduler.step()
                self.critic_scheduler.step()

            total_time += epoch_total_time
            curr_frames = self.num_frames_per_epoch if self.epoch_num > 1 else self.num_actors * self.num_warmup_steps
            self.frame += curr_frames

            self._log_epoch_stats(
                step_time, play_time, update_time, epoch_total_time,
                actor_losses, critic1_losses, critic2_losses,
                critic_grad_norms, actor_grad_norms, train_metrics, eval_metrics,
                total_time=total_time,
            )

            should_exit = False
            mean_rewards = -np.inf

            if self.game_rewards.current_size > 0:
                mean_rewards = self.game_rewards.get_mean()
                mean_lengths = self.game_lengths.get_mean()

                if self.epoch_num % self.log_interval == 0 or bool(train_metrics):
                    self.writer.add_scalar('rewards/step', mean_rewards, self.frame)
                    self.writer.add_scalar('rewards/time', mean_rewards, total_time)
                    self.writer.add_scalar('episode_lengths/step', mean_lengths, self.frame)
                    self.writer.add_scalar('episode_lengths/time', mean_lengths, total_time)

                checkpoint_name = f"{self.config['name']}_ep_{self.epoch_num}_rew_{mean_rewards}"
                if self.save_freq > 0 and self.epoch_num % self.save_freq == 0:
                    self.save(os.path.join(self.nn_dir, 'last_' + checkpoint_name))

                if mean_rewards > self.last_mean_rewards and self.epoch_num >= self.save_best_after:
                    print('saving next best rewards: ', mean_rewards)
                    self.last_mean_rewards = mean_rewards
                    self.save(os.path.join(self.nn_dir, self.config['name']))
                    if self.last_mean_rewards > self.config.get('score_to_win', float('inf')):
                        print('Maximum reward achieved. Network won!')
                        self.save(os.path.join(self.nn_dir, checkpoint_name))
                        should_exit = True

            if self.epoch_num >= self.max_epochs and self.max_epochs != -1:
                if self.game_rewards.current_size == 0:
                    print('WARNING: Max epochs reached before any env terminated at least once')
                    mean_rewards = -np.inf
                rew_str = str(mean_rewards).replace('[', '_').replace(']', '_')
                self.save(os.path.join(self.nn_dir, f"last_{self.config['name']}_ep_{self.epoch_num}_rew_{rew_str}"))
                print('MAX EPOCHS NUM!')
                should_exit = True

            if self.frame >= self.max_frames and self.max_frames != -1:
                if self.game_rewards.current_size == 0:
                    print('WARNING: Max frames reached before any env terminated at least once')
                    mean_rewards = -np.inf
                rew_str = str(mean_rewards).replace('[', '_').replace(']', '_')
                self.save(os.path.join(self.nn_dir, f"last_{self.config['name']}_frame_{self.frame}_rew_{rew_str}"))
                print('MAX FRAMES NUM!')
                should_exit = True

            if should_exit:
                return self.last_mean_rewards, self.epoch_num


# Backwards-compatibility alias for train.py's 'fast_td3' registration
FastTD3Agent = MTFastTD3Agent
