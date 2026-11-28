# PaCo (`paco_a2c_builder.py`) — Architecture & Implementation Guide

Reference guide for the Parameter-Compositional (PaCo) multi-task network in [`paco_a2c_builder.py`](paco_a2c_builder.py), covering how basis composition works across trunk and multi-head output layers and why each uses a different matrix-multiplication order.

---

## 1. End-to-End Flow

In PaCo (*Parameter-Compositional Multi-Task RL*, Sun et al.), every layer stores **`K` basis weight matrices** $V_1, \dots, V_K$ (and basis biases $b_1, \dots, b_K$). Each task $\tau \in \{0, \dots, T-1\}$ learns a single $K$-dimensional softmax mixing vector $w_\tau$ that depends **only on the task ID** (not on the state/observation).

Default MT50 dimensions ([`meta-world-mt-paco-PPO.yaml`](../../cfg/train/meta-world-mt-paco-PPO.yaml)):
- `B = 32,768` (PPO minibatch), `T = 50` (tasks), `K = 20` (basis components), `D = 400` (hidden width), `num_layers = 3` (trunk depth), `out = 4` (actor actions) / `1` (critic value).

```
obs (B, obs_dim + T)
 ├── true_obs (B, obs_dim) ──────────────────────────────────┐
 └── task_one_hot (B, T)                                     │
      └── TaskEncoder: nn.Embedding(T, K) -> Softmax         │
           ├── w     (B, K)   [per-sample task weights]      │
           └── w_all (T, K)   [all T unique task weights]    │
                                                             ▼
      CompositionalEncodingNetwork (3 shared CompositionalLayers, uses w)
                                │
                          reprs (B, D)
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼ (multi_head=False)                            ▼ (multi_head=True)
  CompositionalLayer                         MultiHeadCompositionalLayer
  (1 shared head, uses w)                    (T per-task heads, uses w_all + task_indices)
        │                                               │
        └───────────────────────┬───────────────────────┘
                                ▼
                     actor (B, 4), critic (B, 1)
```

- **`PACOSharedPPONetwork`** (`separate: False`, default): one shared `TaskEncoder` and 3-layer trunk feeding separate actor and critic output heads.
- **`PACOPPONetwork`** (`separate: True`): independent `TaskEncoder`, trunk, and output head for actor and critic.
- **`TaskEncoder`**: literally `nn.Embedding(T, K)` followed by `Softmax(dim=-1)`. Exposes `forward(task_one_hot) -> w (B, K)` and `all_weights() -> w_all (T, K)`.

---

## 2. Core Math Identity: LHS vs. RHS

Every compositional layer (all 3 trunk layers + the output head) computes the same linear combination of `K` basis linear layers. By linearity of matrix multiplication, there are two **mathematically identical** ways to evaluate it:

$$\underbrace{\left(\sum_{k=1}^{K} w_k V_k\right) x}_{\text{LHS: combine } K \text{ matrices first}} \;=\; \underbrace{\sum_{k=1}^{K} w_k (V_k x)}_{\text{RHS: multiply } x \text{ first, then combine } K \text{ outputs}}$$

(The same identity holds for the bias term $\sum_k w_k b_k$.)

Which side is fast depends on whether the `K` basis matrices are **shared across all tasks** or **separate per task**:

| Layer | Basis shape `V_hat` | Strategy | Why |
| :--- | :--- | :--- | :--- |
| **3 trunk layers** (`CompositionalLayer`) | `(K, D, D)` — **shared** across all `T` tasks | **RHS** (multiply `x` first, then weight `K` outputs) | `x` multiplies the same `K` matrices for every sample (zero-copy `.expand()`). Gathering `(B, D, D)` per sample for LHS would allocate **21 GB**. |
| **Multi-head output** (`MultiHeadCompositionalLayer`) | `(T, K, out, D)` — **per-task** heads | **LHS** (combine `K` per task first, then gather `[task_indices]`) | Each task has its own `K` head matrices and `out` is tiny (`4` or `1`). Combining `K` over `T = 50` tasks first shrinks memory **20×** (`4.2 GB → 210 MB`). |

---

## 3. Trunk Layers (`CompositionalLayer` — RHS)

In the 3 trunk layers (and the single-head output layer), all `T = 50` tasks share one set of `K = 20` basis matrices `V_hat: (K, out, in)` and biases `b_hat: (K, out)`.

`CompositionalLayer.forward()` runs **two `bmm`s** — the first batched over `K` to compute all `K` products $V_k x + b_k$ in parallel, and the second batched over `B` to take each sample's weighted sum with $w$:

```python
# Inputs (trunk layer on MT50: B=32768, K=20, in=400, out=400):
#   x:     (B, in)       -- features entering this layer
#   w:     (B, K)        -- each sample's task softmax weights
#   V_hat: (K, in, out)  -- K shared basis weight matrices (stored transposed to avoid transpose() and keep fused-Adam grad strides aligned when out=1)
#   b_hat: (K, out)      -- K shared basis bias vectors

# 1. Zero-copy view of x repeated along a leading K axis (stride 0, no memory copied)
x_exp = x.unsqueeze(0).expand(K, B, in)                        # (K, B, in)

# 2. First bmm (batched over K): runs K standard (B, in) @ (in, out) matmuls in one kernel
#    (K, 1, out) + (K, B, in) @ (K, in, out) -> (K, B, out)
#    Slice y[k, i] equals (V_k @ x[i] + b_k)
y = torch.baddbmm(b_hat.unsqueeze(1), x_exp, V_hat)            # (K, B, out)

# 3. Group each sample's K candidate output vectors together
y = y.transpose(0, 1)                                                # (B, K, out)

# 4. Second bmm (batched over B): weight each sample's K outputs by w[i] and sum over K
#    (B, 1, K) @ (B, K, out) -> (B, 1, out) -> (B, out)
#    Row y[i] equals sum_k w[i, k] * (V_k @ x[i] + b_k)
y = torch.bmm(w.unsqueeze(1), y).squeeze(1)                          # (B, out)

y = self._activation(y)                                              # (B, out)
```

> **Note (init bug fix):** `V_hat` is initialized from one orthogonal base matrix expanded across `K`, and must call `.clone()` before wrapping in `nn.Parameter(v_hat.expand(K, -1, -1).clone())` so the `K` basis matrices do not alias the same 0-stride memory.

---

## 4. Multi-Head Output Layer (`MultiHeadCompositionalLayer` — LHS)

When `multi_head=True`, each of the `T = 50` tasks has its own `K = 20` output matrices (`V_hat: (T, K, out, D)` and `b_hat: (T, K, out)`). Because a minibatch of `B = 32,768` rows mixes all 50 tasks together, every sample `i` must use its own task's head (`task_indices[i]`).

### Why the old loop and naive gather were slow
1. **Old implementation (`nn.ModuleList` loop):** Stored 50 separate `CompositionalLayer` modules and looped `for t in range(50): if mask.any(): f[mask] = heads[t](x[mask], w[mask])` — causing ~100 GPU→CPU syncs per forward pass, 50 small kernel launches, and breaking `torch.compile`.
2. **Naive loop-free attempt (gather first → combine `K`):** Copying the `MultiHeadLinear` pattern by indexing `V_hat[task_indices]` first copies **all `K = 20` matrices** for every sample in the batch into a `(B, K, out, D)` tensor (**4.2 GB** on MT50!) and repeats the same weighted sum ~655× per task (`71.6 ms`).

### Our solution (combine `K` per task first → gather)
Because `w` comes from `TaskEncoder` and depends **only on the task ID**, all ~655 samples from task `t` share the exact same composed matrix $W_{\text{eff}}(t) = \sum_k w_{t,k} V_{t,k}$. We pull all `T` softmax rows at once via `w_all = task_encoder.all_weights()`, compute all `T` effective matrices **first** (`320 KB`), and only **then** gather 1 matrix per sample via `w_eff_all[task_indices]` (`210 MB`, 20× smaller):

```python
# Inputs (MT50 actor head: B=32768, T=50, K=20, out=4, D=400):
#   x:            (B, D)           -- trunk features (reprs) entering the output head
#   V_hat:        (T, K, out, D)   -- per-task K basis weight matrices
#   b_hat:        (T, K, out)      -- per-task K basis bias vectors
#   w / w_all:    (B, K) / (T, K)  -- per-sample / per-task softmax weights
#   task_indices: (B,)             -- integer task ID in [0, T) for each sample

# --- Naive loop-free (71.6 ms): gather K matrices per sample FIRST, then combine K ---
v = V_hat[task_indices]                               # (B, K, out, D)   [4.2 GB!]
w_eff = (w[:, :, None, None] * v).sum(dim=1)          # (B, out, D)
out = torch.bmm(w_eff, x.unsqueeze(-1)).squeeze(-1)   # (B, out)

# --- Ours (3.37 ms): combine K per task FIRST (LHS), then gather 1 matrix per sample ---
v_flat = V_hat.reshape(T, K, out * D)                 # (T, K, out * D)  [view]
w_eff_all = torch.bmm(w_all.unsqueeze(1), v_flat)     # (T, 1, out * D)
w_eff_all = w_eff_all.reshape(T, out, D)              # (T, out, D)      [320 KB]

w_eff = w_eff_all[task_indices]                       # (B, out, D)      [210 MB]
out = torch.bmm(w_eff, x.unsqueeze(-1)).squeeze(-1)   # (B, out)

# Same trick for bias: combine K per task first, then gather
b_eff_all = torch.bmm(w_all.unsqueeze(1), b_hat).squeeze(1)  # (T, out)
out = out + b_eff_all[task_indices]                          # (B, out)
```

### Benchmark Impact (MT50, `B = 32,768`, RTX A5500)
- **Head micro-benchmark:** `71.6 → 3.37 ms` (**`21.2×`** faster, max numerical diff `1.9e-6`).
- **End-to-end `PaCo-MH`:** Forward **`11.7×`** faster (`374.3 → 31.9 ms`), Forward+Backward **`1.46×`** faster (`184.4 → 126.3 ms`), `torch.compile(fullgraph=True)` compatible with zero graph breaks.
- **Launch scripts (MT50-rand):** [`exec/ppo_exps/mt50-rand/sh_paco.sh`](../../../exec/ppo_exps/mt50-rand/sh_paco.sh) (`multi_head=False`) and [`exec/ppo_exps/mt50-rand/mh_paco.sh`](../../../exec/ppo_exps/mt50-rand/mh_paco.sh) (`multi_head=True`).
