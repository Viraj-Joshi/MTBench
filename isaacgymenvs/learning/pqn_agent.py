import os
import time
from datetime import datetime

import numpy as np
import torch
from torch import nn
from torch.amp import autocast
from torch.utils.tensorboard import SummaryWriter

from rl_games.algos_torch import model_builder, torch_ext
from rl_games.common import vecenv
from rl_games.common.a2c_common import print_statistics
from rl_games.interfaces.base_algorithm import BaseAlgorithm


class MTPQNAgent(BaseAlgorithm):
    """Multi-task (and single-task) Parallel Q-Network (PQN) agent."""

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
        self.ppo_device = self._device
        print('Env info:\n', self.env_info)

        self.observation_space = self.env_info['observation_space']
        self.obs_shape = self.observation_space.shape
        self.num_agents = self.env_info.get('agents', 1)
        self.rewards_shaper = config['reward_shaper']

        # Action space (discrete or multi_discrete)
        action_space = self.env_info['action_space']
        if hasattr(action_space, 'n'):
            self.actions_num = action_space.n
            self.action_dim = 1
            self.num_bins_per_dim = None
            self.action_space_type = "discrete"
        else:
            self.action_dim = self.actions_num = action_space.shape[0]
            self.num_bins_per_dim = int(action_space.nvec[0])
            self.action_space_type = "multi_discrete"

        # Hyperparameters
        self.name = base_name
        self.gamma = float(config["gamma"])
        self.q_lambda = float(config["q_lambda"])
        self.horizon = int(config.get("horizon", config.get("num_steps_per_episode", 16)))
        self.num_minibatches = int(config["num_minibatches"])
        self.mini_epochs = int(config.get("mini_epochs", 1))
        self.normalize_input = config.get("normalize_input", False)
        self.disable_bootstrap = config.get("disable_bootstrap", False)

        self.epsilon_decay = config.get("epsilon_decay", True)
        self.start_e = float(config['start_e'])
        self.end_e = float(config['end_e'])
        self.exploration_fraction = float(config['exploration_fraction'])
        self.max_grad_norm = float(config.get("max_grad_norm", 10.0))
        self.critic_lr = float(config["critic_lr"])
        self.anneal_lr = bool(config.get("anneal_lr", False))

        self.max_epochs = config.get('max_epochs', -1)
        self.max_frames = config.get('max_frames', -1)
        self.save_best_after = config.get('save_best_after', 500)
        self.save_freq = config.get('save_frequency', 0)
        self.print_stats = config.get('print_stats', True)

        self.amp_enabled = bool(config.get("mixed_precision", False)) and torch.cuda.is_available()
        self.amp_dtype = torch.bfloat16

        env_obj = getattr(self.vec_env, "env", None)
        self.max_env_steps = config.get("max_env_steps", getattr(env_obj, "max_episode_length", 1000))

        self.num_frames_per_epoch = self.num_actors * self.horizon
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

        # Multi-task metadata (optional: supports single-task envs cleanly too)
        extras = getattr(env_obj, "extras", {}) or {}
        self.all_task_indices = extras.get("task_indices", None)
        self.task_embedding_dim = (
            int(torch.unique(self.all_task_indices).shape[0])
            if self.all_task_indices is not None
            else 0
        )

        obs_shape = torch_ext.shape_whc_to_cwh(self.obs_shape)
        net_config = {
            'obs_dim': obs_shape[0],
            'input_shape': obs_shape,
            'normalize_value': False,
            'normalize_input': self.normalize_input,
            'num_bins_per_dim': self.num_bins_per_dim,
            'actions_num': self.actions_num,
            'action_space_type': self.action_space_type,
        }
        if self.all_task_indices is not None:
            net_config['task_indices'] = self.all_task_indices
            net_config['task_embedding_dim'] = self.task_embedding_dim

        self.model = self.network.build(net_config).to(self._device)
        print("Number of Agents", self.num_actors)

        self._critic_params = list(self.model.parallel_q_network.critic.parameters())
        use_cuda = str(self._device).startswith("cuda")
        self.critic_optimizer = torch.optim.RAdam(
            self._critic_params,
            lr=self.critic_lr,
            betas=config.get("critic_betas", [0.9, 0.999]),
            foreach=use_cuda,
        )
        self.c_loss = nn.MSELoss()

        # Preallocated rollout buffers (created lazily in init_tensors)
        self._rollout_bufs = None

        # torch.compile over critic inference and minibatch loss
        self.use_torch_compile = bool(config.get("use_torch_compile", True)) and use_cuda
        if self.use_torch_compile:
            self._act_fn = torch.compile(self._act_from_norm_obs)
            self._critic_loss_fn = torch.compile(self._compute_critic_loss)
        else:
            self._act_fn = self._act_from_norm_obs
            self._critic_loss_fn = self._compute_critic_loss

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
        self.dones = torch.zeros((batch_size,), dtype=torch.bool, device=self._device)

        obs_dim = self.observation_space.shape[0]
        self._rollout_bufs = (
            torch.empty((self.horizon, self.num_actors, obs_dim), device=self._device, dtype=torch.float32),
            torch.empty((self.horizon, self.num_actors, self.action_dim), device=self._device, dtype=torch.long),
            torch.empty((self.horizon, self.num_actors), device=self._device, dtype=torch.float32),
            torch.empty((self.horizon, self.num_actors), device=self._device, dtype=torch.float32),
            torch.empty((self.horizon, self.num_actors), device=self._device, dtype=torch.float32),
            torch.empty((self.horizon, self.num_actors), device=self._device, dtype=torch.float32),
        )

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
        state = {'critic': self.model.parallel_q_network.critic.state_dict()}
        if self.normalize_input:
            if hasattr(self.model, 'running_mean_stds'):
                state['running_mean_stds'] = self.model.running_mean_stds.state_dict()
            elif hasattr(self.model, 'running_mean_std'):
                state['running_mean_std'] = self.model.running_mean_std.state_dict()
        return state

    def set_weights(self, weights):
        self.model.parallel_q_network.critic.load_state_dict(weights['critic'])
        if self.normalize_input:
            if 'running_mean_stds' in weights and hasattr(self.model, 'running_mean_stds'):
                self.model.running_mean_stds.load_state_dict(weights['running_mean_stds'])
            elif 'running_mean_std' in weights and hasattr(self.model, 'running_mean_std'):
                self.model.running_mean_std.load_state_dict(weights['running_mean_std'])

    def get_full_state_weights(self):
        state = self.get_weights()
        state['epoch'] = self.epoch_num
        state['frame'] = self.frame
        state['critic_optimizer'] = self.critic_optimizer.state_dict()
        return state

    def set_full_state_weights(self, weights, set_epoch=True):
        self.set_weights(weights)
        if set_epoch:
            self.epoch_num = weights['epoch']
            self.frame = weights['frame']
        self.critic_optimizer.load_state_dict(weights['critic_optimizer'])
        self.last_mean_rewards = weights.get('last_mean_rewards', -1e9)
        if self.vec_env is not None and weights.get('env_state') is not None:
            self.vec_env.set_env_state(weights['env_state'])

    def save(self, fn):
        torch_ext.save_checkpoint(fn, self.get_full_state_weights())

    def restore(self, fn, set_epoch=True):
        print("PQN restore")
        self.set_full_state_weights(torch_ext.load_checkpoint(fn), set_epoch=set_epoch)

    # ------------------------------------------------------------------
    # Observation / action / environment helpers
    # ------------------------------------------------------------------

    def _to_obs_tensor(self, obs):
        if isinstance(obs, dict):
            obs = obs['obs']
        if isinstance(obs, torch.Tensor):
            self.is_tensor_obses = True
            return obs
        dtype = torch.uint8 if self.observation_space.dtype == np.uint8 else torch.float32
        return torch.as_tensor(obs, dtype=dtype, device=self._device)

    def preproc_obs(self, obs, update: bool = True):
        if isinstance(obs, dict):
            obs = obs['obs']
        if not self.normalize_input:
            return obs
        if self.all_task_indices is not None:
            return self.model.norm_obs(obs, self.all_task_indices, update=update)
        return self.model.norm_obs(obs, update=update)

    def env_reset(self):
        with torch.no_grad():
            return self._to_obs_tensor(self.vec_env.reset())

    def env_step(self, actions):
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()
        obs, rewards, dones, infos = self.vec_env.step(actions)
        obs_t = self._to_obs_tensor(obs)
        rewards_t = rewards.to(self._device) if isinstance(rewards, torch.Tensor) else torch.from_numpy(rewards).to(self._device)
        dones_t = dones.to(self._device) if isinstance(dones, torch.Tensor) else torch.from_numpy(dones).to(self._device)
        return obs_t, rewards_t, dones_t, infos

    def _act_from_norm_obs(self, norm_obs: torch.Tensor):
        with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
            q_values = self.model.critic(norm_obs)
        if self.action_space_type == "multi_discrete":
            max_q_values, max_actions = torch.max(q_values, dim=2)
            state_values = max_q_values.mean(dim=-1)
        else:
            max_q_values, max_actions = torch.max(q_values, dim=1)
            state_values = max_q_values
        return state_values.float(), max_actions

    def act(self, obs, update_norm: bool = False):
        norm_obs = self.preproc_obs(obs, update=update_norm)
        return self._act_fn(norm_obs)

    def _discrete_to_env_action(self, action: torch.Tensor) -> torch.Tensor:
        if self.action_space_type == "multi_discrete":
            if self.num_bins_per_dim == 2:
                return torch.where(action == 0, -1.0, 1.0)
            if self.num_bins_per_dim == 3:
                return action.float() - 1.0
            spacing = 2.0 / (self.num_bins_per_dim - 1)
            return action.float() * spacing - 1.0
        else:
            if self.actions_num == 2:
                return torch.where(action == 0, -1.0, 1.0)
            if self.actions_num == 3:
                return action.float() - 1.0
            return action

    def _compute_critic_loss(self, mb_obs: torch.Tensor, mb_actions: torch.Tensor, mb_returns: torch.Tensor):
        with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
            q_values = self.model.critic(mb_obs)
            if self.action_space_type == "multi_discrete":
                chosen_q = q_values.gather(2, mb_actions.unsqueeze(-1)).squeeze(-1)
                old_val = chosen_q.mean(dim=-1)
            else:
                old_val = q_values.gather(1, mb_actions).squeeze(-1)
            loss = self.c_loss(mb_returns, old_val.float())
        return loss, old_val.detach()

    @staticmethod
    def linear_schedule(start_e: float, end_e: float, duration: float, t: int) -> float:
        slope = (end_e - start_e) / max(duration, 1.0)
        return max(slope * t + start_e, end_e)

    # ------------------------------------------------------------------
    # Rollout, Q(lambda), and SGD update
    # ------------------------------------------------------------------

    def play_steps(self):
        total_time_start = time.time()
        total_update_time = 0.0
        step_time = 0.0
        critic_losses = []

        obs_dim = self.observation_space.shape[0]
        action_dim = self.action_dim
        num_envs = self.num_actors

        obses, actions, values, rewards, not_dones, not_terminals = self._rollout_bufs
        obs = self.obs

        total_timesteps = max(1, self.max_epochs) * self.num_actors * self.horizon
        if self.anneal_lr and self.max_epochs > 0:
            frac = max(0.0, 1.0 - (self.epoch_num - 1.0) / self.max_epochs)
            self.critic_optimizer.param_groups[0]["lr"] = frac * self.critic_lr

        # Keep model in train mode for online obs_norm updates, eval mode for critic dropout/BN
        self.model.parallel_q_network.eval()
        if self.normalize_input:
            if hasattr(self.model, 'running_mean_stds'):
                self.model.running_mean_stds.train()
            elif hasattr(self.model, 'running_mean_std'):
                self.model.running_mean_std.train()

        epsilon = self.end_e
        for s in range(self.horizon):
            if self.epsilon_decay:
                t_step = self.frame + self.num_actors * (s + 1)
                epsilon = self.linear_schedule(
                    self.start_e, self.end_e, self.exploration_fraction * total_timesteps, t_step
                )

            with torch.no_grad():
                norm_obs = self.preproc_obs(obs.float(), update=True)
                obses[s] = norm_obs
                state_values, max_action = self._act_fn(norm_obs)
                values[s] = state_values

                if self.action_space_type == "multi_discrete":
                    random_action = torch.randint(0, self.num_bins_per_dim, (num_envs, action_dim), device=self._device)
                    explore = (torch.rand((num_envs, 1), device=self._device) < epsilon)
                    action = torch.where(explore, random_action, max_action)
                    actions[s] = action
                else:
                    random_action = torch.randint(0, self.actions_num, (num_envs,), device=self._device)
                    explore = (torch.rand((num_envs,), device=self._device) < epsilon)
                    action = torch.where(explore, random_action, max_action)
                    actions[s] = action.unsqueeze(-1)

                env_action = self._discrete_to_env_action(action)

                step_start = time.time()
                next_obs, reward, done, infos = self.env_step(env_action)
                step_time += time.time() - step_start

            rewards[s] = self.rewards_shaper(reward)

            self.current_rewards += reward
            self.current_lengths += 1

            done_bool = done.bool()
            if 'time_outs' in infos:
                trunc_bool = infos['time_outs'].to(self._device).bool()
            else:
                trunc_bool = (self.current_lengths >= self.max_env_steps) & done_bool

            # Only scan done_indices when episodes actually ended (zero extra sync on non-terminal steps)
            if 'episode' in infos or not hasattr(self.vec_env.env, 'cumulatives'):
                done_indices = done.nonzero(as_tuple=False)[::self.num_agents]
                if done_indices.numel() > 0:
                    self.game_rewards.update(self.current_rewards[done_indices])
                    self.game_lengths.update(self.current_lengths[done_indices])
                self.algo_observer.process_infos(infos, done_indices)

            not_done_reset = (~done_bool).float()
            self.current_rewards.mul_(not_done_reset)
            self.current_lengths.mul_(not_done_reset.long())

            # Bootstrap value on time-limit truncations, zero out true terminals, never leak returns across resets
            not_dones[s] = not_done_reset
            if self.disable_bootstrap:
                not_terminals[s] = not_done_reset
            else:
                not_terminals[s] = (trunc_bool | ~done_bool).float()

            self.dones = done_bool
            obs = next_obs

        self.obs = obs

        # Compute Q(lambda) targets:
        # - non-terminal (done=0): r + gamma * (lambda * returns[t+1] + (1 - lambda) * values[t+1])
        # - timeout (done=1, trunc=1): r + gamma * values[t+1] (no return leak from next episode)
        # - true terminal (done=1, trunc=0): r
        with torch.no_grad():
            returns = torch.empty_like(rewards)
            next_values, _ = self.act(obs.float(), update_norm=False)
            returns[self.horizon - 1] = rewards[self.horizon - 1] + self.gamma * not_terminals[self.horizon - 1] * next_values
            for t in range(self.horizon - 2, -1, -1):
                lam = self.q_lambda * not_dones[t]
                returns[t] = rewards[t] + self.gamma * not_terminals[t] * (
                    lam * returns[t + 1] + (1.0 - lam) * values[t + 1]
                )

        # Optimize the Q-network on GPU-shuffled minibatches
        self.set_train()
        batch_size = self.horizon * num_envs
        minibatch_size = batch_size // self.num_minibatches

        b_obses = obses.reshape(batch_size, obs_dim)
        b_actions = actions.reshape(batch_size, action_dim)
        b_returns = returns.reshape(batch_size)

        last_val_mean = None
        update_time_start = time.time()
        for _ in range(self.mini_epochs):
            # Generate permutation on GPU and gather once per mini-epoch so minibatches are contiguous views
            perm = torch.randperm(batch_size, device=self._device)
            s_obses = b_obses[perm]
            s_actions = b_actions[perm]
            s_returns = b_returns[perm]

            b_critic_losses = []
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                critic_loss, old_val = self._critic_loss_fn(
                    s_obses[start:end], s_actions[start:end], s_returns[start:end]
                )

                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self._critic_params, self.max_grad_norm)
                self.critic_optimizer.step()

                b_critic_losses.append(critic_loss.detach())
                last_val_mean = old_val

            critic_losses.append(torch.stack(b_critic_losses).mean())

        critic_val_scalar = last_val_mean.float().mean().item() if last_val_mean is not None else 0.0
        total_update_time = time.time() - update_time_start
        total_time = time.time() - total_time_start
        play_time = max(1e-9, total_time - total_update_time)

        return step_time, play_time, total_update_time, total_time, critic_losses, critic_val_scalar, epsilon

    def train_epoch(self):
        return self.play_steps()

    def train(self):
        self.init_tensors()
        self.algo_observer.after_init(self)
        total_time = 0.0
        self.obs = self.env_reset()

        while True:
            self.epoch_num += 1
            step_time, play_time, update_time, epoch_total_time, critic_losses, critic_values, epsilon = self.train_epoch()

            total_time += epoch_total_time
            curr_frames = self.num_frames_per_epoch
            self.frame += curr_frames

            fps_step = curr_frames / max(step_time, 1e-9)
            fps_step_inference = curr_frames / max(play_time, 1e-9)
            fps_total = curr_frames / max(epoch_total_time, 1e-9)

            print_statistics(
                self.print_stats, curr_frames, step_time, play_time, epoch_total_time,
                self.epoch_num, self.max_epochs, self.frame, self.max_frames,
            )

            self.writer.add_scalar('performance/step_inference_rl_update_fps', fps_total, self.frame)
            self.writer.add_scalar('performance/step_inference_fps', fps_step_inference, self.frame)
            self.writer.add_scalar('performance/step_fps', fps_step, self.frame)
            self.writer.add_scalar('performance/rl_update_time', update_time, self.frame)
            self.writer.add_scalar('performance/step_inference_time', play_time, self.frame)
            self.writer.add_scalar('performance/step_time', step_time, self.frame)
            self.writer.add_scalar('losses/c_loss', torch_ext.mean_list(critic_losses).item(), self.frame)
            self.writer.add_scalar('info/critic_value', critic_values, self.frame)
            self.writer.add_scalar('info/epochs', self.epoch_num, self.frame)
            self.writer.add_scalar('info/epsilon', epsilon, self.frame)
            self.algo_observer.after_print_stats(self.frame, self.epoch_num, total_time)

            should_exit = False
            mean_rewards = -np.inf

            if self.game_rewards.current_size > 0:
                mean_rewards = self.game_rewards.get_mean()
                mean_lengths = self.game_lengths.get_mean()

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


# Backwards-compatibility alias for train.py's 'q_learning' registration
PQNAgent = MTPQNAgent
