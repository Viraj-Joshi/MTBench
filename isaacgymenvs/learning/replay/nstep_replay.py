import torch

from isaacgymenvs.learning.replay.simple_replay import create_buffer


class NStepReplay:
    def __init__(self, obs_dim: int,
                 action_dim: int,
                 num_envs: int = 1,
                 nstep: int = 3,
                 device: str = 'cuda',
                 gamma: float = 0.99
                 ):
        self.num_envs = num_envs
        self.nstep = nstep
        self.obs_dim = obs_dim
        self.device = device
        ret = create_buffer(capacity=(self.num_envs, self.nstep),
                            obs_dim=obs_dim, action_dim=action_dim,
                            device=device)
        self.nstep_buf_obs, self.nstep_buf_action, self.nstep_buf_next_obs, \
        self.nstep_buf_reward, self.nstep_buf_done = ret
        self.nstep_buf_trunc = torch.zeros((self.num_envs, self.nstep, 1), dtype=torch.bool, device=device)
        self.nstep_count = 0
        self.ptr = 0
        self.gamma = gamma
        self.gamma_array = torch.tensor([self.gamma ** i for i in range(self.nstep)], dtype=torch.float32, device=device).view(1, -1, 1)
        self._step_arange = torch.arange(self.nstep, dtype=torch.long, device=device)

    @torch.no_grad()
    def reset(self):
        """Clear buffered transitions (e.g. after evaluation resets all environments)."""
        self.nstep_count = 0
        self.ptr = 0

    @torch.no_grad()
    def add_to_buffer(self, obs, actions, rewards, next_obs, dones, truncations=None):
        """
        Add a trajectory slice of shape [num_envs, horizon, ...] and return n-step transitions.

        When `truncations` is None, returns the legacy 6-tuple
        `(obs, actions, rewards, next_obs, dones, effective_steps)` for compatibility with
        callers like MTSACAgent. When `truncations` is provided, returns a 7-tuple with
        `truncations` appended and stops n-step returns at either `done` or `truncation`.
        """
        return_trunc = truncations is not None
        if self.nstep > 1:
            obs_list, action_list, reward_list, next_obs_list, done_list, effective_steps_list = [], [], [], [], [], []
            trunc_list = [] if return_trunc else None
            horizon = obs.shape[1]
            for i in range(horizon):
                slot = self.ptr
                self.nstep_buf_obs[:, slot] = obs[:, i]
                self.nstep_buf_next_obs[:, slot] = next_obs[:, i]
                self.nstep_buf_action[:, slot] = actions[:, i]
                self.nstep_buf_reward[:, slot] = rewards[:, i]
                self.nstep_buf_done[:, slot] = dones[:, i].bool()
                if return_trunc:
                    self.nstep_buf_trunc[:, slot] = truncations[:, i].bool()
                else:
                    self.nstep_buf_trunc[:, slot] = False

                self.ptr = (slot + 1) % self.nstep
                self.nstep_count += 1
                if self.nstep_count < self.nstep:
                    continue

                oldest = self.ptr
                order = (oldest + self._step_arange) % self.nstep

                obs_list.append(self.nstep_buf_obs[:, oldest].clone())
                action_list.append(self.nstep_buf_action[:, oldest].clone())

                reward, next_ob, done, effective_steps, trunc = compute_nstep_return_ring(
                    nstep_buf_next_obs=self.nstep_buf_next_obs,
                    nstep_buf_done=self.nstep_buf_done,
                    nstep_buf_trunc=self.nstep_buf_trunc,
                    nstep_buf_reward=self.nstep_buf_reward,
                    gamma_array=self.gamma_array,
                    order=order,
                    step_arange=self._step_arange,
                    oldest=oldest,
                    nstep=self.nstep,
                )
                reward_list.append(reward)
                next_obs_list.append(next_ob)
                done_list.append(done)
                effective_steps_list.append(effective_steps)
                if return_trunc:
                    trunc_list.append(trunc)

            if len(obs_list) == 0:
                empty_obs = obs.new_empty((0, *obs.shape[2:]))
                empty_act = actions.new_empty((0, *actions.shape[2:]))
                empty_rew = rewards.new_empty((0, 1))
                empty_done = torch.empty((0, 1), dtype=torch.bool, device=self.device)
                empty_eff = rewards.new_empty((0, 1))
                if return_trunc:
                    return empty_obs, empty_act, empty_rew, empty_obs, empty_done, empty_eff, empty_done
                return empty_obs, empty_act, empty_rew, empty_obs, empty_done, empty_eff

            if len(obs_list) == 1:
                out_obs, out_act, out_rew, out_next, out_done, out_eff = (
                    obs_list[0], action_list[0], reward_list[0],
                    next_obs_list[0], done_list[0], effective_steps_list[0]
                )
                if return_trunc:
                    return out_obs, out_act, out_rew, out_next, out_done, out_eff, trunc_list[0]
                return out_obs, out_act, out_rew, out_next, out_done, out_eff

            out_obs = torch.cat(obs_list)
            out_act = torch.cat(action_list)
            out_rew = torch.cat(reward_list)
            out_next = torch.cat(next_obs_list)
            out_done = torch.cat(done_list)
            out_eff = torch.cat(effective_steps_list)
            if return_trunc:
                return out_obs, out_act, out_rew, out_next, out_done, out_eff, torch.cat(trunc_list)
            return out_obs, out_act, out_rew, out_next, out_done, out_eff
        else:
            effective_steps = torch.ones_like(rewards)
            if return_trunc:
                return obs, actions, rewards, next_obs, dones.bool(), effective_steps, truncations.bool()
            return obs, actions, rewards, next_obs, dones, effective_steps


def compute_nstep_return_ring(
    nstep_buf_next_obs: torch.Tensor,
    nstep_buf_done: torch.Tensor,
    nstep_buf_trunc: torch.Tensor,
    nstep_buf_reward: torch.Tensor,
    gamma_array: torch.Tensor,
    order: torch.Tensor,
    step_arange: torch.Tensor,
    oldest: int,
    nstep: int,
):
    """Sync-free, static-shape n-step return computation directly over a ring buffer."""
    # Reorder only the tiny [E, nstep, 1] scalar buffers chronologically
    ordered_done = nstep_buf_done[:, order, 0]       # [E, nstep] bool
    ordered_trunc = nstep_buf_trunc[:, order, 0]     # [E, nstep] bool
    ordered_reward = nstep_buf_reward[:, order, :]   # [E, nstep, 1] float

    boundary = ordered_done | ordered_trunc
    has_boundary = boundary.any(dim=1)
    first_boundary = torch.where(
        has_boundary,
        boundary.to(torch.int8).argmax(dim=1),
        torch.full_like(has_boundary, nstep - 1, dtype=torch.long),
    )

    mask = step_arange.unsqueeze(0) <= first_boundary.unsqueeze(1)  # [E, nstep] bool
    effective_n_steps = (first_boundary + 1).to(ordered_reward.dtype).unsqueeze(-1)
    discounted_rewards = (ordered_reward * gamma_array * mask.unsqueeze(-1)).sum(dim=1)

    # Gather terminal flags and final next_obs directly from the ring buffer (zero full-obs copy)
    final_slot = (oldest + first_boundary) % nstep
    slot_idx_1 = final_slot.view(-1, 1, 1)
    done = nstep_buf_done.gather(1, slot_idx_1).squeeze(1)
    trunc = nstep_buf_trunc.gather(1, slot_idx_1).squeeze(1)
    slot_idx_obs = slot_idx_1.expand(-1, 1, nstep_buf_next_obs.shape[-1])
    next_obs = nstep_buf_next_obs.gather(1, slot_idx_obs).squeeze(1)

    return discounted_rewards, next_obs, done, effective_n_steps, trunc


def compute_nstep_return(nstep_buf_next_obs, nstep_buf_done, nstep_buf_reward, gamma_array):
    """Backwards-compatible sync-free n-step return over a chronological buffer."""
    buf_done = nstep_buf_done.squeeze(-1).bool()
    nstep = buf_done.shape[1]
    has_done = buf_done.any(dim=1)
    first_done = torch.where(
        has_done,
        buf_done.to(torch.int8).argmax(dim=1),
        torch.full_like(has_done, nstep - 1, dtype=torch.long),
    )
    step_arange = torch.arange(nstep, device=buf_done.device, dtype=torch.long)
    mask = step_arange.unsqueeze(0) <= first_done.unsqueeze(1)
    effective_n_steps = (first_done + 1).unsqueeze(-1)
    discounted_rewards = (nstep_buf_reward * gamma_array * mask.unsqueeze(-1)).sum(dim=1)

    idx_1 = first_done.view(-1, 1, 1)
    done = buf_done.unsqueeze(-1).gather(1, idx_1).squeeze(1)
    next_obs = nstep_buf_next_obs.gather(1, idx_1.expand(-1, 1, nstep_buf_next_obs.shape[-1])).squeeze(1)
    return discounted_rewards, next_obs, done, effective_n_steps
