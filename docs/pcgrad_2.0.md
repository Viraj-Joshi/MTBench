# PCGrad 2.0 — Fast Exact PCGrad (`vmap(grad)` + `(T, T)` Basis-Space Projection)

Technical walkthrough of the PCGrad 2.0 optimization in [`isaacgymenvs/learning/grad_mani.py`](../isaacgymenvs/learning/grad_mani.py) and [`isaacgymenvs/learning/mt_a2c_agent.py`](../isaacgymenvs/learning/mt_a2c_agent.py), the `norm_obs` double-update bug caught during parity verification, and MT50 benchmark results.

---

## 1. Why Original PCGrad Was ~16× Slower Than Vanilla PPO

On MT50 (`T = 50` tasks, `B = 32,768` minibatch, `[256, 128, 64]` critic with `P = 64,257` parameters), original PCGrad (`pcgrad_backward` + `_project_conflicting`) ran at **`~8.7k–9.5k` total FPS** (~**10 hours** for 250M frames, ~**30 hours** for 1B frames) — spending >95% of wall time inside two bottlenecks:

1. **50× redundant full-batch backwards (`719 ms` / minibatch):**
   - `compute_loss()` ran **one** forward pass over all `B = 32,768` rows, producing a per-sample critic loss `c_loss: (B,)`.
   - `pcgrad_backward()` sliced `losses = [c_loss[task_indices == t].mean() for t in range(50)]` and called `torch.autograd.grad(losses[t], critic_params, retain_graph=True)` **50 separate times**.
   - Even though `losses[t]` only depended on task `t`'s `~655` rows, every `.backward()` multiplied `0.0` through the other 98% of the `32,768`-row forward graph — doing **`50 × 32,768`** rows of backward compute instead of `32,768`.
   - Calling backward multiple times on one graph also required `retain_graph=True`, which is unsupported by PyTorch's AOTAutograd — forcing `torch.compile` to be disabled completely.

2. **Nested Python conflict-projection loop (`3,713 ms` / minibatch — 3.7 seconds!):**
   ```python
   # Original _project_conflicting (O(T^2 * P) + 2,500 GPU->CPU syncs)
   pc_grad = copy.deepcopy(grads)                      # clones 50 * 8 = 400 GPU tensors
   for g_i in pc_grad:                                 # T = 50
       random.shuffle(grads)
       for g_j in grads:                               # T = 50 -> 2,500 pairs
           g_i_g_j = sum(torch.dot(a.flat, b.flat)...) # 20,000 tiny dot kernels
           if g_i_g_j < 0:                             # 2,500 blocking GPU->CPU syncs!
               g_j_norm_sq = torch.norm(torch.cat(...)) ** 2
               for a, b in zip(g_i, g_j):
                   a -= g_i_g_j * b / g_j_norm_sq      # 20,000 tiny vector updates
   ```

---

## 2. PCGrad 2.0 — Part 1: Single-Pass Per-Task Gradients via `vmap(grad)`

Implemented in [`build_vmap_critic_grad_fn`](../isaacgymenvs/learning/grad_mani.py) and [`_compute_vmap_critic_grads`](../isaacgymenvs/learning/grad_mani.py) (shared by both PCGrad and CAGrad).

Instead of running one full-batch forward and backpropping 50 times with `retain_graph=True`, we pack the shuffled minibatch by task ID and compute all `T` per-task gradients in **one batched `torch.func.vmap(torch.func.grad(...))` call**:

```python
# Inputs (MT50: B=32768, T=50, D=89, P=64257):
#   obs: (B, D), old_values: (B, 1), returns: (B, 1), task_indices: (B,) in [0, T)

# 1. Sort and pack into rectangular (T, pad_c, ...) tensors + binary mask
order = torch.argsort(task_indices)
sorted_tids = task_indices[order]
counts = torch.bincount(sorted_tids, minlength=T)          # (T,) ~635..680 rows/task
pad_c = ((int(counts.max()) + 63) // 64) * 64              # rounded up to multiple of 64
pos = torch.arange(B) - starts[sorted_tids]                # slot 0..counts[t]-1 within task t

obs_pad[sorted_tids, pos] = obs[order]                     # (T, pad_c, D)
ov_pad[sorted_tids, pos]  = old_values[order]              # (T, pad_c, 1)
ret_pad[sorted_tids, pos] = returns[order]                 # (T, pad_c, 1)
mask[sorted_tids, pos]    = 1.0                            # (T, pad_c), 0.0 on padding
inv_counts = 1.0 / counts.clamp(min=1)                     # (T,)

# 2. Define exact single-task mean critic loss (masks out padding slots)
def per_task_loss(mlp_params, val_params, x, old_v, ret, mask, inv_count):
    h = functional_call(critic_mlp, mlp_params, (x,))
    v = value_act(functional_call(value_layer, val_params, (h,)))
    l = default_critic_loss(old_v, v, curr_e_clip, ret, clip_value).squeeze(-1)
    return (l * mask).sum() * inv_count                    # exact loss[task == t].mean()

# 3. Vectorize grad() across axis 0 (all T tasks in parallel, sharing params via in_dims=None)
vmap_grad_fn = torch.compile(
    vmap(func_grad(per_task_loss, argnums=(0, 1)), in_dims=(None, None, 0, 0, 0, 0, 0)),
    dynamic=True,
)
mlp_grads, val_grads = vmap_grad_fn(mlp_params, val_params, obs_pad, ov_pad, ret_pad, mask, inv_counts)

# 4. Flatten each parameter's (T, *shape) grad into G: (T, P)
G = torch.cat([g.reshape(T, -1) for g in all_grads], dim=1) # (T, P)
```

- **Why it's fast:** Total backward rows drop from `50 × 32,768` → `50 × 704 ≈ 35,200` (**~50× fewer FLOPs**), there is **no `retain_graph=True`**, and both the actor (`a_loss.backward()`) and `vmap_grad_fn` stay fully `torch.compile`d.
- **Measured:** `719.3 ms → ~4.1 ms` (**~175× faster**), max gradient difference vs. `50× autograd.grad`: **`2.98e-8`**.

---

## 3. PCGrad 2.0 — Part 2: Exact `(T, T)` Basis-Space Projection

Implemented in [`_project_conflicting_fast`](../isaacgymenvs/learning/grad_mani.py).

### The Linear-Algebra Trick
Let $G \in \mathbb{R}^{T \times P}$ be the matrix whose $t$-th row is task $t$'s original critic gradient $g_t \in \mathbb{R}^P$.

In PCGrad, each task's projected gradient $g_i^{\text{pc}}$ starts at $g_i$, and every projection step only subtracts a scalar multiple of another **original** gradient $g_j$:

$$g_i^{\text{pc}} \leftarrow g_i^{\text{pc}} - \frac{\min(g_i^{\text{pc}} \cdot g_j,\, 0)}{\|g_j\|^2} \, g_j$$

Therefore, $g_i^{\text{pc}}$ **always** stays a linear combination of the `T` original rows of $G$:

$$g_i^{\text{pc}} = C[i] \, G, \qquad C \in \mathbb{R}^{T \times T} \text{ initialized to } I_T$$

Now precompute the symmetric **`T × T` Gram matrix** **once** on GPU: $GG = G G^\top \in \mathbb{R}^{50 \times 50}$, with diagonal `norms_sq = diag(GG)`. Then:

1. **Dot products shrink from length `P = 64,257` to length `T = 50` (1,285× smaller!):**
   $$g_i^{\text{pc}} \cdot g_j = (C[i] \, G) \cdot g_j = C[i] \cdot (G G^\top)_{:, j} = \sum_{m=0}^{T-1} C[i, m] \, GG[j, m]$$
2. **Updating $g_i^{\text{pc}}$ becomes a single scalar subtraction in $C$ (no `(P,)` vector ops, no `if dot < 0:` CPU syncs!):**
   $$C[i, j] \mathrel{-}= \frac{\min(\text{dot}_i,\, 0)}{\|g_j\|^2}$$
3. **Final mean gradient never even materializes the `(T, P)` projected gradients:**
   $$g_{\text{merged}} = \frac{1}{T} \sum_{i=0}^{T-1} g_i^{\text{pc}} = \frac{1}{T} \sum_{i=0}^{T-1} (C[i] \, G) = \underbrace{\left(\frac{1}{T} \sum_{i=0}^{T-1} C[i]\right)}_{\text{weights } (T,)} G$$

### Implementation (Compiled with `torch.compile` under `@torch.no_grad()`)

```python
# Input: G (T, P) = flattened per-task critic gradients (detached)
@torch.no_grad()
def _project_conflicting_fast(G: torch.Tensor) -> torch.Tensor:
    T = G.shape[0]
    GG = G @ G.t()                                              # (T, T)  -- 1 matmul
    norms_sq = GG.diag().clamp(min=1e-12)                       # (T,)
    C = torch.eye(T, dtype=G.dtype, device=G.device)            # (T, T)  -- basis coeffs
    perms = torch.argsort(torch.rand(T, T, device=G.device), dim=1)  # (T, T) random partner order
    row_idx = torch.arange(T, device=G.device)

    for k in range(T):
        j = perms[:, k]                                         # (T,) each task's k-th partner
        dots = (C * GG[j]).sum(dim=-1)                          # (T,) = g_i^pc · g_{j_i}
        coeff = torch.clamp(dots, max=0.0) / norms_sq[j]        # (T,) 0 if dot >= 0 (0 CPU syncs!)
        C[row_idx, j] -= coeff                                  # update all T tasks in parallel

    weights = C.mean(dim=0)                                     # (T,)
    return weights @ G                                          # (P,)  -- 1 matmul
```

- **Complexity:** $O(T^2 P)$ + `2,500` CPU syncs → $O(T P + T^3)$ + **0 CPU syncs**.
- **Measured:** `3,712.7 ms → 2.57 ms` (**`1,445×` faster**), max numerical diff vs. original `_project_conflicting` for the same shuffle order: **`3.73e-9`**.
- **Important detail (`@torch.no_grad()` + `.detach()`):** Because `vmap_grad_fn` runs inside grad mode, `G` initially carried `requires_grad=True`; without `@torch.no_grad()` + `G.detach()`, `torch.compile`'s AOTAutograd tried to trace a backward graph through the in-place `C[row_idx, j] -= coeff` and failed with a tensor-version error. Detaching `G` and decorating with `@torch.no_grad()` compiles it as a clean forward-only inference kernel.

---

## 4. The Subtle `norm_obs` Double-Update Bug We Caught & Fixed

### What Happened
During the 250M parity check, New PCGrad reached **41.1%** success vs. Old PCGrad's **29.4%**. To make sure that gap wasn't a math bug, we ran an exact 1-step gradient comparison on the full `MTModelA2CContinuousLogStd` model (`meta-world-mt-pcgrad-PPO.yaml`) and immediately spotted a **18.9% relative difference** in per-task gradients — which vanished to **`2.98e-8`** as soon as `model.eval()` was set.

The root cause was in our initial `PCGradA2CAgent.compute_loss()` / `CAGradA2CAgent.compute_loss()` override:

```python
# BUGGY VERSION:
def compute_loss(self, input_dict):
    if self._use_vmap_critic:
        obs_norm = raw_model.norm_obs(obs_batch, task_indices, task_indices).detach()  # <-- 1st update!
        self._last_critic_batch = (obs_norm, ...)
    return super().compute_loss(input_dict)  # calls self.model(batch_dict) -> norm_obs()  <-- 2nd update!
```

Because `meta-world-mt-base-PPO.yaml` sets **`normalize_input: True`**, `MTModelNetwork.norm_obs(..., update=True)` updates `self.running_mean_stds` (`running_mean`, `running_var`, `count`) in-place whenever `training == True`. Calling `raw_model.norm_obs(...)` *before* `super().compute_loss(input_dict)` caused two unintended side effects:
1. `running_mean_stds` was updated **twice** on every minibatch (advancing its running sample count 2× faster during early training).
2. The critic's `vmap(grad)` saw observations normalized with the **post-1st-update** stats, while the actor inside `super().compute_loss()` saw observations normalized with the **post-2nd-update** stats.

### The Fix
`MTModelNetwork.norm_obs` already accepts an `update: bool = True` flag ([`mt_models.py`](../isaacgymenvs/learning/mt_models.py)). Calling `super().compute_loss(input_dict)` **first** (updating `running_mean_stds` exactly once) and then normalizing with `update=False` gives both actor and critic the exact same normalized observations with zero extra stats updates:

```python
# FIXED VERSION (in PCGradA2CAgent & CAGradA2CAgent):
def compute_loss(self, input_dict):
    out = super().compute_loss(input_dict)  # updates running_mean_stds ONCE
    if self._use_vmap_critic:
        raw_model = getattr(self.model, '_orig_mod', self.model)
        obs_batch = self._preproc_obs(input_dict['obs'])
        task_indices = input_dict['task_indices']
        obs_norm = raw_model.norm_obs(obs_batch, task_indices, task_indices, update=False).detach()
        self._last_critic_batch = (obs_norm, input_dict['old_values'], input_dict['returns'])
    return out
```

With this fix, 1-step parity between Old and New PCGrad is:
- **Per-task gradient matrix `G`:** `2.98e-8` max diff (exact).
- **Merged PCGrad gradient (same shuffle order):** `3.73e-9` max diff (exact).
- **Merged PCGrad gradient (independent shuffles):** norm `0.1624` vs. `0.1616`, cosine similarity `0.9919`.

*(Note: even with exact per-step math, long 250M single-seed RL runs will naturally diverge in trajectory because `_project_conflicting_fast` draws random task permutations from PyTorch's CUDA RNG via `torch.rand` rather than Python's `random.shuffle`.)*

---

## 5. Benchmark & 250M Parity Summary (MT50-rand, RTX A5500)

### Micro-Benchmark (`B = 32,768`, `T = 50`, `[256, 128, 64]` critic)
| Step | Old PCGrad | PCGrad 2.0 | Speedup | Max Diff |
| :--- | ---: | ---: | ---: | ---: |
| Per-task gradients | `719.3 ms` | **`4.1 ms`** | **~175×** | `2.98e-8` |
| Conflict projection | `3,712.7 ms` | **`2.57 ms`** | **`1,445×`** | `3.73e-9` |
| **Total / minibatch** | **`4,432.0 ms`** | **`~6.7 ms`** | **`~660×`** | — |

### End-to-End 250M MT50-rand Runs (`num_envs=8192`, `seed=42`, `vjoshi/MTBench2`)
| Run | Wall Time (250M) | Median Total FPS | Success @ 50M | Success @ 150M | Success @ 231–250M |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Old PCGrad** (`use_fast_pcgrad=False`) | ~630 min (~10.5 hrs) | 8,706 FPS | 17.2% | 22.2% | 29.4% (@ 233M) |
| **PCGrad 2.0** (`use_fast_pcgrad=True`) | **35.5 min** | **114,813 FPS** | 26.5% | 32.3% | **41.1%** (@ 250M) |

- Both `PCGradA2CAgent` and `CAGradA2CAgent` expose `+train.params.config.pcgrad.use_fast_pcgrad=False` / `+train.params.config.cagrad.use_fast_cagrad=False` toggles to fall back to the original `retain_graph` implementation for A/B checks.
