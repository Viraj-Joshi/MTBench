import numpy as np
import torch

from isaacgymenvs.utils.torch_jit_utils import to_torch


MIN_XY_SEPARATION = 0.15


def sample_separated_reset(env, env_ids, reset_space):
    if env.fixed and torch.any(env.last_rand_vecs[env_ids] != 0):
        return

    low, high = reset_space.low, reset_space.high
    vectors = np.random.uniform(low, high, size=(len(env_ids), low.size))
    too_close = np.linalg.norm(vectors[:, :2] - vectors[:, 3:5], axis=1) < MIN_XY_SEPARATION
    # Resample complete vectors to match Farama's conditional reset distribution.
    while too_close.any():
        vectors[too_close] = np.random.uniform(low, high, size=(too_close.sum(), low.size))
        too_close = np.linalg.norm(vectors[:, :2] - vectors[:, 3:5], axis=1) < MIN_XY_SEPARATION
    env.last_rand_vecs[env_ids] = to_torch(vectors, device=env.device)
