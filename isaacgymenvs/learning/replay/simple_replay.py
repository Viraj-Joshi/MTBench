import torch

def create_buffer(capacity, obs_dim, action_dim, device='cuda'):
    if isinstance(capacity, int):
        capacity = (capacity,)
    buf_obs_size = (*capacity, obs_dim) if isinstance(obs_dim, int) else (*capacity, *obs_dim)
    buf_obs = torch.empty(buf_obs_size,
                          dtype=torch.float32, device=device)
    buf_action = torch.empty((*capacity, int(action_dim)),
                             dtype=torch.float32, device=device)
    buf_reward = torch.empty((*capacity, 1),
                             dtype=torch.float32, device=device)
    buf_next_obs = torch.empty(buf_obs_size,
                               dtype=torch.float32, device=device)
    buf_done = torch.empty((*capacity, 1),
                           dtype=torch.bool, device=device)
    return buf_obs, buf_action, buf_next_obs, buf_reward, buf_done


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, action_dim: int, device='cpu'):
        self.obs_dim = obs_dim
        if isinstance(obs_dim, int):
            self.obs_dim = (self.obs_dim,)
        self.action_dim = action_dim
        self.device = device
        self.next_p = 0
        self.if_full = False
        self.cur_capacity = 0
        self.capacity = int(capacity)

        ret = create_buffer(capacity=self.capacity, obs_dim=obs_dim, action_dim=action_dim, device=device)
        self.buf_obs, self.buf_action, self.buf_next_obs, self.buf_reward, self.buf_done = ret

        self.buf_trunc = torch.zeros((self.capacity, 1), dtype=torch.bool, device=device)
        self.buf_effective_n_steps = torch.empty((self.capacity, 1), dtype=torch.float32, device=device)

    @torch.no_grad()
    def add_to_buffer(self, trajectory):
        if len(trajectory) == 7:
            obs, actions, rewards, next_obs, dones, effective_n_steps, truncations = trajectory
            truncations = truncations.reshape(-1, 1).bool()
        else:
            obs, actions, rewards, next_obs, dones, effective_n_steps = trajectory
            truncations = None

        obs = obs.reshape(-1, *self.obs_dim)
        actions = actions.reshape(-1, self.action_dim)
        rewards = rewards.reshape(-1, 1)
        next_obs = next_obs.reshape(-1, *self.obs_dim)
        dones = dones.reshape(-1, 1).bool()
        effective_n_steps = effective_n_steps.reshape(-1, 1)

        n = rewards.shape[0]
        if n == 0:
            return
        p = self.next_p + n

        if p >= self.capacity:
            self.if_full = True
            first = self.capacity - self.next_p
            if first > 0:
                self.buf_obs[self.next_p:self.capacity] = obs[:first]
                self.buf_action[self.next_p:self.capacity] = actions[:first]
                self.buf_reward[self.next_p:self.capacity] = rewards[:first]
                self.buf_next_obs[self.next_p:self.capacity] = next_obs[:first]
                self.buf_done[self.next_p:self.capacity] = dones[:first]
                self.buf_effective_n_steps[self.next_p:self.capacity] = effective_n_steps[:first]
                if truncations is not None:
                    self.buf_trunc[self.next_p:self.capacity] = truncations[:first]
                else:
                    self.buf_trunc[self.next_p:self.capacity] = False

            rem = p - self.capacity
            if rem > 0:
                self.buf_obs[0:rem] = obs[-rem:]
                self.buf_action[0:rem] = actions[-rem:]
                self.buf_reward[0:rem] = rewards[-rem:]
                self.buf_next_obs[0:rem] = next_obs[-rem:]
                self.buf_done[0:rem] = dones[-rem:]
                self.buf_effective_n_steps[0:rem] = effective_n_steps[-rem:]
                if truncations is not None:
                    self.buf_trunc[0:rem] = truncations[-rem:]
                else:
                    self.buf_trunc[0:rem] = False
            p = rem
        else:
            self.buf_obs[self.next_p:p] = obs
            self.buf_action[self.next_p:p] = actions
            self.buf_reward[self.next_p:p] = rewards
            self.buf_next_obs[self.next_p:p] = next_obs
            self.buf_done[self.next_p:p] = dones
            self.buf_effective_n_steps[self.next_p:p] = effective_n_steps
            if truncations is not None:
                self.buf_trunc[self.next_p:p] = truncations
            else:
                self.buf_trunc[self.next_p:p] = False

        self.next_p = p
        self.cur_capacity = self.capacity if self.if_full else self.next_p

    @torch.no_grad()
    def sample_batch(self, batch_size, device=None, return_truncations: bool = False):
        target_device = self.device if device is None else device
        indices = torch.randint(self.cur_capacity, size=(batch_size,), device=self.device)
        obs = self.buf_obs[indices]
        actions = self.buf_action[indices]
        rewards = self.buf_reward[indices]
        next_obs = self.buf_next_obs[indices]
        dones = self.buf_done[indices]
        eff_n = self.buf_effective_n_steps[indices]
        truncs = self.buf_trunc[indices] if return_truncations else None

        if target_device != self.device:
            obs = obs.to(target_device)
            actions = actions.to(target_device)
            rewards = rewards.to(target_device)
            next_obs = next_obs.to(target_device)
            dones = dones.to(target_device)
            eff_n = eff_n.to(target_device)
            if truncs is not None:
                truncs = truncs.to(target_device)

        if return_truncations:
            return obs, actions, rewards, next_obs, dones, eff_n, truncs
        return obs, actions, rewards, next_obs, dones.float(), eff_n
