# `isaacgymenvs/learning/networks` — Architecture & Optimization Notes

Reference notes covering the shared builder base, key performance optimizations, and bug fixes for the multi-task network architectures in this folder.

---

## 1. Shared Base Module (`base_a2c_builder.py`)

`rl_games` splits network construction into two classes: a **builder** (factory registered by name in `train.py`) and a **network** (the actual `nn.Module`). When `rl_games` instantiates a policy, it runs:

```python
builder = Builder()                  # registered via model_builder.register_network(...)
builder.load(params)                 # stores the YAML params.network dict
net = builder.build(name, **kwargs)  # passes runtime args (input_shape, actions_num, task_indices, ...)
```

[`base_a2c_builder.py`](base_a2c_builder.py) factors out both layers so each architecture only implements its own model:

- **`BaseMTBuilder(NetworkBuilder)`**: Implements `load(params)`. Implements `build(name, **kwargs)` by returning `self.network_cls(self.params, **kwargs)`. Subclasses just define an inner `class Network(BaseContinuousA2CNetwork)` and set `network_cls = Network`.
- **`BaseContinuousA2CNetwork(BaseNetwork)`**: The shared `nn.Module` base that parses common config (`load_common_params`), creates/initializes `self.sigma` (`_init_continuous_sigma`), implements `rl_games`'s hooks (`is_separate_critic`, `is_rnn`, `get_default_rnn_state`), and provides `forward(obs_dict) -> (mu, sigma, value, states)` (calling `self.actor(obs)` + `self.critic(obs)` when `separate=True`, or `mu, value = self.actor(obs)` when `separate=False`).
- **Shared layers**: `TaskEmbedder` (optional learned `nn.Embedding` replacing the trailing one-hot task ID), `MultiHeadLinear` (batched 1-layer task-indexed head), and `MultiHeadMLP` (batched arbitrary-depth task-indexed MLP head, see §2.1).

Used by `soft_modularization_a2c`, `care_a2c`, `moore_a2c`, `paco_a2c`, `bro_a2c`, `simba_v2_a2c`, `asymmetric_depth_a2c`, and `grpo` (`asymmetric_a2c_builder.py` is kept standalone for its custom LSTM/SAPG/discrete paths).

---

## 2. Critical Performance Optimizations

All timings below were measured on **MT50 (`T = 50` tasks, `B = 32,768` PPO minibatch, `obs_dim = 89`, `act_dim = 4`)** on an NVIDIA RTX A5500 using CUDA events with TF32 enabled.

### 2.1 Batched Multi-Head via `torch.bmm` (`MultiHeadLinear` / `MultiHeadMLP`)
- **Files:** `base_a2c_builder.py`, `care_a2c_builder.py`, `moore_a2c_builder.py`
- **Problem:** Multi-head CARE and MOORE previously looped `for i, task_idx in enumerate(unique_task_indices)` with `if mask.any(): f[mask] = self._output_heads[i](x[mask])`. On MT50 this caused ~100 GPU→CPU syncs per forward pass, launched 50 tiny linear kernels, and broke `torch.compile`.
- **Fix:**
  - `MultiHeadLinear` (1-layer head, e.g. `head.units=[]`): stores `weight: (T, out_features, in_features)` and `bias: (T, out_features)`, gathers `w = weight[task_indices]` and `b = bias[task_indices]`, and runs one `torch.bmm(w, x.unsqueeze(-1)).squeeze(-1) + b`. Zero CPU syncs, `torch.compile(fullgraph=True)` compatible.
  - `MultiHeadMLP` (used by `moore_a2c` for arbitrary `head.units`): uses the same zero-sync path when `head.units=[]`; when hidden layers are present, packs the batch once into `(T, max_count, in_features)` and runs each layer via `torch.bmm(h, W.transpose(1, 2)) + b.unsqueeze(1)` so hidden layers never materialize a `(B, hidden, in)` tensor (~60 MB vs 13.4 GB on MT50).
- **Impact:** `CARE-MH` F+B **`2.24×`** faster (`122.7 → 54.9 ms`); `MOORE-MH` Fwd **`5.02×`** faster eager (`317.9 → 63.3 ms`); adding `[256]` or `[256, 256]` hidden head layers to `MOORE-MH` adds only `+2.9` / `+5.3 ms` F+B at `B=32,768`.

### 2.2 Per-Task Encoder Deduplication (`ContextEncoder` / `TaskEncoder`)
- **Files:** `care_a2c_builder.py`, `moore_a2c_builder.py`, `soft_modularized_network.py`
- **Problem:** Each `B = 32,768` minibatch only contains `T = 50` unique task IDs (repeated ~655× each). Previously:
  - `CARE`'s `ContextEncoder` ran a `768 → 1536 → 768 → 50 → 50` MLP on all `32,768` rows in both actor and critic.
  - `MOORE` and `Soft-Mod`'s `TaskEncoder` ran their MLPs on all `32,768` one-hot rows.
- **Fix:** Within every forward pass (no cross-step staleness; indexing `[task_indices]` lets PyTorch autograd accumulate gradients across duplicate task rows automatically during backward):
  - `CARE`: evaluate `self.embedding[1:]` + `self.mlp` on `self.embedding[0].weight` (`(T, 768)`), then index `[task_indices]`.
  - `MOORE` & `Soft-Mod`: evaluate `self.mlp(self._task_eye)` (`(T, T)` non-persistent buffer, `persistent=False`), then index `[torch.argmax(embedding, dim=-1)]`.
- **Impact (on top of §2.1):**
  - `CARE-MH`: Fwd **`2.70×`** (`36.9 → 13.7 ms`), F+B **`1.83×`** (`102.1 → 55.8 ms`)
  - `MOORE-MH`: Fwd **`2.19×`** (`101.9 → 46.6 ms`), F+B **`1.19×`** (`207.6 → 174.7 ms`)
  - `Soft-Mod`: Fwd **`1.07×`** (`13.7 → 12.8 ms`), F+B **`1.03×`** (`40.2 → 38.9 ms`)

### 2.3 Contiguous Gram-Schmidt in MOORE (`OrthogonalLayer1D`)
- **File:** `moore_a2c_builder.py`
- **Problem:** Previous `OrthogonalLayer1D.forward()` transposed `(E, B, D) → (B, E, D)`, ran `32,768` tiny `1×400 @ 400×i` batched matmuls (`gemmk1_kernel`), and grew `basis = torch.cat([basis, wnorm], dim=1)` every iteration (causing 28 DtoD memory copies per step).
- **Fix:** Runs Classical Gram-Schmidt directly in the contiguous `(E, B, D)` layout using a Python list of `(B, D)` slices (`(v * u).sum(dim=-1, keepdim=True) * u`) with a single `torch.stack(basis, dim=0)` at the end. (Original implementation is kept commented directly below for reference.)
- **Impact:** `OrthogonalLayer1D` micro-benchmark **`7.05×`** faster under `torch.compile` (`64.5 → 9.15 ms`, max diff `4.5e-8`). End-to-end compiled `MOORE-MH` F+B **`4.81×`** faster (`354.7 → 73.7 ms`; Fwd **`15.8×`** faster).

### 2.4 Batched `bmm` Routing Contraction in Soft-Modularization
- **File:** `soft_modularized_network.py` (`SoftModularizedMLP`, `SharedPPOSoftModularizedMLP`)
- **Problem:** `p.unsqueeze(-1) * x.unsqueeze(0).repeat(num_experts, 1, 1, 1)` materialized a 4D `(E_out, E_in, B, D)` copy in global memory at every layer before summing over `dim=1`.
- **Fix:** Replaced with a single batched matmul `torch.bmm(p, x.transpose(0, 1)).transpose(0, 1)` directly on `probs` `(L-1, B, E_out, E_in)` (exact `0.0` eager diff; also avoids a Triton 3.0 `misaligned address` codegen bug when `num_experts=2` under `torch.compile`).
- **Impact:** End-to-end `Soft-Mod` F+B **`1.27×`** eager (`68.5 → 53.8 ms`), **`2.20×`** compiled (`68.5 → 31.2 ms`).

### 2.5 Per-Task Composed Weights in PaCo (`MultiHeadCompositionalLayer`)
- **File:** `paco_a2c_builder.py` (full architecture & pseudocode walkthrough in [`PACO_README.md`](PACO_README.md))
- **Summary:** Every PaCo layer combines `K = 20` basis matrices with task-only softmax weights $w$ ($\left(\sum_k w_k V_k\right) x = \sum_k w_k (V_k x)$). While the 3 shared trunk layers (`CompositionalLayer`) multiply `x` first and combine the `K` outputs, the multi-head output layer (`MultiHeadCompositionalLayer`, `V_hat: (T, K, out, D)`) combines `K` over the `T = 50` tasks **first** (`W_eff_all: (T, out, D)` = 320 KB) before indexing `[task_indices]` (`(B, out, D)` = 210 MB) — avoiding the 4.2 GB `(B, K, out, D)` intermediate and eliminating the original 50-head Python loop (~100 CPU syncs).
- **Impact:** Head time dropped `71.6 → 3.37 ms` (**`21.2×`**, max diff `1.9e-6`); end-to-end `PaCo-MH` Fwd **`11.7×`** faster (`374.3 → 31.9 ms`), F+B **`1.46×`** faster (`184.4 → 126.3 ms`).

### 2.6 PQN & FastTD3 Network Fixes
- **`pq_network.py`:** Removed `if torch.isnan(obs).any():` from `QNetwork.forward()` (caused 49 GPU→CPU syncs/epoch and broke `torch.compile`).
- **`td3_builder.py` / `td3_simba_v2_builder.py`:**
  - Fixed SimbaV2 `Actor` accidentally reading `critic` hyperparameters instead of `actor`.
  - Replaced `explore()` CPU syncs with sync-free GPU ops and shared vectorized 2D `scatter_add_` C51 distributional projection.
  - Added explicit `device=device` on `nn.Embedding` task embeddings.