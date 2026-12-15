import copy
import random
from typing import List, Tuple

import torch
import numpy as np
from scipy.optimize import minimize
from torch.func import functional_call, grad as func_grad, vmap
from rl_games.common import common_losses



###############  PCGrad Implemenation ################

def _project_conflicting(grads: List[Tuple[torch.Tensor]]):
    pc_grad = copy.deepcopy(grads)
    for g_i in pc_grad:
        random.shuffle(grads)
        for g_j in grads:
            g_i_g_j = sum(
                [
                    torch.dot(torch.flatten(grad_i), torch.flatten(grad_j))
                    for grad_i, grad_j in zip(g_i, g_j)
                ]
            )
            if g_i_g_j < 0:
                g_j_norm_square = (
                    torch.norm(torch.cat([torch.flatten(g) for g in g_j])) ** 2
                )
                for grad_i, grad_j in zip(g_i, g_j):
                    grad_i -= g_i_g_j * grad_j / g_j_norm_square

    merged_grad = [sum(g) for g in zip(*pc_grad)]
    # by default use reduction mean
    merged_grad = [g / len(grads) for g in merged_grad]

    return merged_grad

@torch.no_grad()
def _project_conflicting_fast(G: torch.Tensor) -> torch.Tensor:
    """Exact PCGrad projection in the (T, T) task-gradient basis (zero CPU syncs).

    Every projected gradient stays a linear combination of the T original rows of G:
        pc_grad[i] = C[i] @ G,  initialized with C = I_T.
    Then dot(pc_grad[i], G[j]) = (C[i] @ GG[:, j]), and subtracting alpha * G[j]
    is simply C[i, j] -= alpha. Finally, mean_i(pc_grad[i]) = C.mean(0) @ G.
    """
    n_tasks = G.shape[0]
    GG = G @ G.t()  # (T, T)
    norms_sq = GG.diag().clamp(min=1e-12)
    C = torch.eye(n_tasks, dtype=G.dtype, device=G.device)
    perms = torch.argsort(torch.rand(n_tasks, n_tasks, device=G.device), dim=1)
    row_idx = torch.arange(n_tasks, device=G.device)

    for k in range(n_tasks):
        j = perms[:, k]
        dots = (C * GG[j]).sum(dim=-1)
        coeff = torch.clamp(dots, max=0.0) / norms_sq[j]
        C[row_idx, j] -= coeff

    weights = C.mean(dim=0)  # (T,)
    merged = weights @ G     # (P,)
    return merged


def _write_flat_grad(shared_parameters, flat_grad: torch.Tensor, grad_dims: List[int]):
    offset = 0
    for param, dim in zip(shared_parameters, grad_dims):
        param.grad = flat_grad[offset : offset + dim].contiguous().view_as(param)
        offset += dim


def pcgrad_backward(loss, extra_losses, task_indices, shared_parameters, use_fast_proj: bool = True):
    """ Backward pass with PCGrad algorithm to implement gradients. Extra losses
    can be viewed as extra tasks.
    """
    losses = []
    tids = torch.unique(task_indices)
    for tid in tids:
        mask = task_indices == tid
        losses.append(loss[mask].mean())
    losses += extra_losses

    shared_grads = []
    for l in losses:
        shared_grads.append(
            torch.autograd.grad(l, shared_parameters, retain_graph=True)
        )

    if use_fast_proj:
        grad_dims = [p.numel() for p in shared_parameters]
        G = torch.stack([torch.cat([g.reshape(-1) for g in sg]) for sg in shared_grads], dim=0)
        merged = _project_conflicting_fast(G)
        _write_flat_grad(shared_parameters, merged, grad_dims)
    else:
        non_conflict_shared_grads = _project_conflicting(shared_grads)
        for p, g in zip(shared_parameters, non_conflict_shared_grads):
            p.grad = g


###############  CAGrad Implemenation ################

def grad2vec(shared_params, grads, grad_dims, task):
    # store the gradients
    grads[:, task].fill_(0.0)
    cnt = 0
    # for mm in m.shared_modules():
    #     for p in mm.parameters():

    for param in shared_params:
        grad = param.grad
        if grad is not None:
            grad_cur = grad.data.detach().clone()
            beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
            en = sum(grad_dims[: cnt + 1])
            grads[beg:en, task].copy_(grad_cur.data.view(-1))
        cnt += 1

def _proj_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex (Duchi et al., 2008)."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


def _solve_cagrad_spg(A: np.ndarray, c: float, max_iter: int = 150) -> np.ndarray:
    """Solve min_{w in Delta} w^T (A b) + c * sqrt(w^T A w + 1e-8) via Spectral Projected Gradient."""
    n = A.shape[0]
    Ab = A.mean(axis=1)
    w = np.ones(n, dtype=np.float64) / n
    Aw = A @ w
    sq = np.sqrt(max(float(w @ Aw), 0.0) + 1e-8)
    f = float(w @ Ab) + c * sq
    g = Ab + c * (Aw / sq)
    step = 1.0 / (np.linalg.norm(g) + 1e-8)

    for _ in range(max_iter):
        d = _proj_simplex(w - step * g) - w
        gd = float(g @ d)
        if abs(gd) < 1e-10:
            break
        t = 1.0
        for _ in range(10):
            w_new = w + t * d
            Aw_new = A @ w_new
            sq_new = np.sqrt(max(float(w_new @ Aw_new), 0.0) + 1e-8)
            f_new = float(w_new @ Ab) + c * sq_new
            if f_new <= f + 1e-4 * t * gd:
                break
            t *= 0.5
        g_new = Ab + c * (Aw_new / sq_new)
        s = w_new - w
        y = g_new - g
        sy = float(s @ y)
        ss = float(s @ s)
        step = float(np.clip(ss / sy, 1e-12, 1e12)) if sy > 1e-16 else step * 2.0
        w, Aw, sq, f, g = w_new, Aw_new, sq_new, f_new, g_new
    return w


def cagrad(grads, alpha=0.5, rescale=1, use_spg=True):
    GG_t = grads.t().mm(grads)  # [num_tasks, num_tasks]
    GG = GG_t.detach().cpu().double().numpy()
    g0_norm = float(np.sqrt(max(GG.mean(), 0.0) + 1e-8))
    c = alpha * g0_norm + 1e-8

    if use_spg:
        w_cpu = _solve_cagrad_spg(GG, c)
    else:
        n_tasks = grads.size(1)
        x_start = np.ones(n_tasks) / n_tasks
        bnds = tuple((0, 1) for _ in x_start)
        cons = {"type": "eq", "fun": lambda x: 1 - sum(x)}
        b = x_start.copy()

        def objfn(x):
            return (
                x.reshape(1, n_tasks).dot(GG).dot(b.reshape(n_tasks, 1))
                + c * np.sqrt(x.reshape(1, n_tasks).dot(GG).dot(x.reshape(n_tasks, 1)) + 1e-8)
            ).sum()

        w_cpu = minimize(objfn, x_start, bounds=bnds, constraints=cons).x

    ww = torch.tensor(w_cpu, dtype=grads.dtype, device=grads.device)
    gw = grads @ ww
    gw_norm = gw.norm()
    lmbda = c / (gw_norm + 1e-8)
    g = grads.mean(1) + lmbda * gw
    if rescale == 0:
        return g, GG, w_cpu
    elif rescale == 1:
        return g / (1 + alpha ** 2), GG, w_cpu
    else:
        return g / (1 + alpha), GG, w_cpu


def overwrite_grad(shared_parameters, newgrad, grad_dims, n_tasks):
    # Note: cagrad() already returns a mean-scale gradient (matching PCGrad / mean loss).
    # Multiplying by n_tasks (50x) was leftover from summed-loss supervised MTL and caused
    # joint clip_grad_norm_(1.0) to crush the actor gradient by ~7x on MT50.
    offset = 0
    for param, dim in zip(shared_parameters, grad_dims):
        this_grad = newgrad[offset : offset + dim].contiguous().view_as(param)
        param.grad = this_grad
        offset += dim


def extract_critic_chain(a2c_net):
    """Return a non-owning nn.Sequential wrapping a feedforward separate critic, or None if unsupported."""
    if not a2c_net.is_separate_critic():
        return None
    if getattr(a2c_net, 'multi_head', False) or getattr(a2c_net, 'has_critic_rnn', False):
        return None
    if hasattr(a2c_net, 'critic_mlp_net') and hasattr(a2c_net, 'value') and hasattr(a2c_net, 'value_act'):
        # AsymmetricA2CBuilder.Network: policy_embedder -> task_embedder -> critic_mlp_net -> value -> value_act
        modules = []
        if hasattr(a2c_net, 'critic_policy_embedder'):
            modules.append(a2c_net.critic_policy_embedder)
        if hasattr(a2c_net, 'critic_task_embedder'):
            modules.append(a2c_net.critic_task_embedder)
        modules.extend([a2c_net.critic_mlp_net, a2c_net.value, a2c_net.value_act])
        return torch.nn.Sequential(*modules)
    if hasattr(a2c_net, 'critic_mlp') and hasattr(a2c_net, 'value') and hasattr(a2c_net, 'value_act'):
        # Standard rl_games A2CBuilder.Network: critic_mlp -> value -> value_act
        return torch.nn.Sequential(a2c_net.critic_mlp, a2c_net.value, a2c_net.value_act)
    return None


def build_vmap_critic_grad_fn(critic_chain, curr_e_clip: float, clip_value: bool, use_compile: bool = True):
    """Build a (optionally compiled) vmap(grad) function for per-task critic gradients."""
    def per_task_loss(params, x, old_v, ret, mask, inv_count):
        v = functional_call(critic_chain, params, (x,))
        l = common_losses.default_critic_loss(old_v, v, curr_e_clip, ret, clip_value).squeeze(-1)
        return (l * mask).sum() * inv_count

    grad_fn = vmap(func_grad(per_task_loss, argnums=0), in_dims=(None, 0, 0, 0, 0, 0))
    if use_compile:
        grad_fn = torch.compile(grad_fn, dynamic=True)
    return grad_fn


def _compute_vmap_critic_grads(
    vmap_grad_fn,
    critic_chain,
    obs: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    task_indices: torch.Tensor,
    num_tasks: int,
):
    """Pack shuffled minibatch by task and compute all T per-task critic gradients in one vmap(grad) pass."""
    device = obs.device
    B = obs.shape[0]
    order = torch.argsort(task_indices)
    sorted_tids = task_indices[order]
    counts = torch.bincount(sorted_tids, minlength=num_tasks)
    max_c = int(counts.max().item())
    # Round padded length up to a multiple of 64 for tensor-core alignment and stable dynamic shapes
    pad_c = ((max_c + 63) // 64) * 64

    starts = torch.zeros(num_tasks, dtype=torch.long, device=device)
    if num_tasks > 1:
        starts[1:] = counts.cumsum(0)[:-1]
    pos = torch.arange(B, device=device) - starts[sorted_tids]

    # Run critic vmap(grad) in fp32 for accurate GG = G @ G.T even when mixed_precision=True
    obs_f = obs.float()
    ov_f = old_values.float()
    ret_f = returns.float()

    obs_pad = torch.zeros(num_tasks, pad_c, obs_f.shape[-1], dtype=torch.float32, device=device)
    ov_pad = torch.zeros(num_tasks, pad_c, ov_f.shape[-1], dtype=torch.float32, device=device)
    ret_pad = torch.zeros(num_tasks, pad_c, ret_f.shape[-1], dtype=torch.float32, device=device)
    mask = torch.zeros(num_tasks, pad_c, dtype=torch.float32, device=device)

    obs_pad[sorted_tids, pos] = obs_f[order]
    ov_pad[sorted_tids, pos] = ov_f[order]
    ret_pad[sorted_tids, pos] = ret_f[order]
    mask[sorted_tids, pos] = 1.0
    inv_counts = torch.where(counts > 0, 1.0 / counts.clamp(min=1).float(), torch.zeros(num_tasks, dtype=torch.float32, device=device))

    params = dict(critic_chain.named_parameters())
    param_grads = vmap_grad_fn(params, obs_pad, ov_pad, ret_pad, mask, inv_counts)

    shared_params = list(params.values())
    grad_dims = [p.numel() for p in shared_params]
    grad_blocks = [param_grads[k].reshape(num_tasks, -1) for k in params]
    grads_T_P = torch.cat(grad_blocks, dim=1)  # (num_tasks, P)

    active = counts > 0
    if not bool(active.all().item()):
        grads_T_P = grads_T_P[active]

    return grads_T_P, shared_params, grad_dims


def vmap_cagrad_critic_backward(
    vmap_grad_fn,
    critic_chain,
    obs: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    task_indices: torch.Tensor,
    num_tasks: int,
    c: float = 0.4,
    grad_scale: float = 1.0,
):
    """Compute per-task critic gradients in a single vmap(grad) pass (no retain_graph) and apply CAGrad."""
    grads_T_P, shared_params, grad_dims = _compute_vmap_critic_grads(
        vmap_grad_fn, critic_chain, obs, old_values, returns, task_indices, num_tasks
    )
    grads = grads_T_P.t()  # (P, n_active)
    g, GTG, w_cpu = cagrad(grads, alpha=c, rescale=1)
    if grad_scale != 1.0:
        g = g * grad_scale
    overwrite_grad(shared_params, g, grad_dims, grads.shape[1])
    return GTG, w_cpu


def vmap_pcgrad_critic_backward(
    vmap_grad_fn,
    critic_chain,
    obs: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    task_indices: torch.Tensor,
    num_tasks: int,
    proj_fn=None,
    grad_scale: float = 1.0,
):
    """Compute per-task critic gradients in a single vmap(grad) pass and apply exact (T, T) PCGrad."""
    grads_T_P, shared_params, grad_dims = _compute_vmap_critic_grads(
        vmap_grad_fn, critic_chain, obs, old_values, returns, task_indices, num_tasks
    )
    fn = _project_conflicting_fast if proj_fn is None else proj_fn
    merged = fn(grads_T_P.detach())
    if grad_scale != 1.0:
        merged = merged * grad_scale
    _write_flat_grad(shared_params, merged, grad_dims)

def cagrad_backward(loss, extra_losses, task_indices, shared_parameters, c=0.4, use_spg=False):
    """ Backward pass with CAGrad algorithm to implement gradients. Extra losses
    can be viewed as extra tasks.
    """
    losses = []
    tids = torch.unique(task_indices)
    for tid in tids:
        mask = task_indices == tid
        losses.append(loss[mask].mean())
    losses += extra_losses
    n_tasks = len(losses)
    
    grad_dims = []
    for param in shared_parameters:
        grad_dims.append(param.data.numel())
    grads = torch.Tensor(sum(grad_dims), n_tasks).to(loss.get_device())

    for i in range(n_tasks):
        losses[i].backward(retain_graph=True)
        grad2vec(shared_parameters, grads, grad_dims, i)
        for p in shared_parameters:
            p.grad = None
    
    g, GTG, w_cpu = cagrad(grads, alpha=c, rescale=1, use_spg=use_spg)
    overwrite_grad(shared_parameters, g, grad_dims, n_tasks)

    return GTG, w_cpu

###############  FAMO Implemenation ################

def famo_backward(loss, extra_losses, task_indices, shared_parameters, c=0.4):
    """ Backward pass with FAMO algorithm to implement gradients. Extra losses
    can be viewed as extra tasks.
    """
    losses = []
    tids = torch.unique(task_indices)
    for tid in tids:
        mask = task_indices == tid
        losses.append(loss[mask].mean())
    for loss in extra_losses:
        for tid in tids:
            mask = task_indices == tid
            losses.append(loss[mask].mean())
    import ipdb; ipdb.set_trace()
    # losses += extra_losses
    n_tasks = len(losses)
    
    grad_dims = []
    for param in shared_parameters:
        grad_dims.append(param.data.numel())
    grads = torch.Tensor(sum(grad_dims), n_tasks).to(loss.get_device())

    for i in range(n_tasks):
        losses[i].backward(retain_graph=True)
        grad2vec(shared_parameters, grads, grad_dims, i)
        for p in shared_parameters:
            p.grad = None
    
    g, GTG, w_cpu = cagrad(grads, alpha=c, rescale=1)
    overwrite_grad(shared_parameters, g, grad_dims, n_tasks)

    return GTG, w_cpu