# MTBench November 2026 Speedups & Engineering Changelog

Detailed summary of the simulator, RL training loop, multi-task architecture, and config optimizations introduced in November 2026.

---

## Headline Benchmarks (Single RTX A5500, `24,576` Envs)

### End-to-End Vanilla PPO (`meta-world-mt-asymmetric-PPO`, `horizon=32`, `units=[512,512,512]`, epochs 5–10)
| Suite | Sim FPS | Total FPS (end-to-end) | Time for 1B frames |
| :--- | ---: | ---: | ---: |
| **MT10** | 285,593 | **223,593** | **1.24 hrs** |
| **MT50** | 214,981 | **179,072** | **1.55 hrs** |

End-to-end MT50 vanilla PPO is **~3× faster** than before, bringing MT50 per-frame training time close to MT10.

### Multi-Task Architecture Speedups (`MT50`, `B = 32,768` minibatch)
| Architecture | Key Optimization | Measured Speedup |
| :--- | :--- | :--- |
| **CARE-MH** | Batched `MultiHeadLinear` (`bmm`) + `ContextEncoder` dedup | **2.24×** head F+B, then **1.83×** F+B (2.70× Fwd) |
| **MOORE-MH** | Contiguous Gram-Schmidt + `MultiHeadLinear` + `TaskEncoder` dedup | **4.81×** compiled F+B (**7.05×** `OrthogonalLayer1D`) |
| **PaCo-MH** | Per-task composed `MultiHeadCompositionalLayer` (`bmm`) | **21.2×** head, **11.7×** E2E Fwd, **1.46×** F+B |
| **Soft-Mod** | Batched `torch.bmm` routing + `TaskEncoder` dedup | **2.20×** compiled F+B (**1.27×** eager) |
| **CAGrad 2.0** | `vmap(grad)` per-task critic + SPG simplex solver + `torch.compile` | **6.47×** E2E MT50 (`26.4k → 171k FPS`, `24,576` envs) |
| **PCGrad 2.0** | `vmap(grad)` per-task critic + exact `(T, T)` basis-space proj ([`pcgrad_2.0.md`](pcgrad_2.0.md)) | **15.8×** E2E MT50 (`9.5k → 150k FPS`, `1,445×` proj) |

---

## 1. Meta-World Simulator (`franka_base.py`, `reward_utils.py`, `task_fns/`)

- **Single-graph `torch.compile` over all 50 tasks' obs + reward pass:** Removed the `specialized_kwargs` dict side-channel, unified all 50 `task_fns` to a pure 16-argument `compute_reward` signature, and stripped `@torch.jit.script` so `FrankaBaseEnvV2` compiles the entire 50-task observation and reward computation into a single FX graph (`task.env.useTorchCompile=True`).
- **Eliminated ~1,000 hidden CPU–GPU syncs and small H2D copies per step:** Gated `if (margin < 0).any():` in [`reward_utils.py`](../isaacgymenvs/tasks/reward_utils.py) behind `check_bounds=False` and removed per-task `.any()` / `.item()` / host `torch.tensor(...)` transfers inside `task_fns/`, stopping the CPU from stalling on every env step.
- **Fused GPU IK and vectorized reset/logging:** Replaced `skrl.ik` with a fused `_damped_ls_ik_pos` kernel and vectorized `reset_idx` and per-task episode logging using `torch.searchsorted`.
- **Fixed `door_unlock` (`tid=15`) reward bug:** Resolved an immediate 100% success bug caused by `door_open` overwriting shared `self.door_dof_{lower,upper}_limits`.

---

## 2. MT-PPO Training Loop (`mt_a2c_agent.py`, `mt_models.py`)

- **Parallelized per-task observation and value normalization:** Replaced sequential per-task normalization loops with `BatchedRunningMeanStd` in [`mt_models.py`](../isaacgymenvs/learning/mt_models.py), normalizing all 50 tasks in parallel on GPU.
- **Vectorized advantage normalization, GPU shuffle, `torch.compile`, and fused Adam:** Vectorized per-task advantage normalization, moved minibatch shuffling onto GPU, and enabled `torch.compile` + fused Adam in [`mt_a2c_agent.py`](../isaacgymenvs/learning/mt_a2c_agent.py).

---

## 3. Multi-Task Network Architectures (`isaacgymenvs/learning/networks/`)

Full implementation notes live in [`networks/README.md`](../isaacgymenvs/learning/networks/README.md) and [`networks/PACO_README.md`](../isaacgymenvs/learning/networks/PACO_README.md).

- **Batched `torch.bmm` multi-head layers (`MultiHeadLinear`):** Replaced 50-task Python `for` loops (`if mask.any()`) in CARE and MOORE with a single task-indexed `torch.bmm` (zero CPU syncs, `torch.compile(fullgraph=True)` compatible).
- **Per-task composed weights in PaCo (`MultiHeadCompositionalLayer`):** Composes each task's `K = 20` basis matrices over `T = 50` tasks *first* (`320 KB`) before indexing `[task_indices]` (`210 MB`), avoiding a `4.2 GB` `(B, K, out, D)` intermediate (`21.2×` faster head). Also fixed a 0-stride `.expand()` aliasing bug in `CompositionalLayer.V_hat`.
- **Per-task encoder deduplication:** Evaluates `CARE`'s `ContextEncoder` and `MOORE` / `Soft-Mod`'s `TaskEncoder` on only the `T` unique task rows per forward pass and indexes `[task_indices]` (exact autograd gradients via backward scatter-add).
- **Contiguous Classical Gram-Schmidt in MOORE (`OrthogonalLayer1D`):** Operates directly in the contiguous `(E, B, D)` layout instead of transposing to `(B, E, D)` and repeatedly concatenating (`7.05×` faster compiled). Also fixed a `TaskEncoder` argument-count bug in `MOORESharedPPONetwork`.
- **Batched `torch.bmm` routing in Soft-Modularization:** Replaced 4D `.repeat()` materialization with `torch.bmm(p, x.transpose(0, 1)).transpose(0, 1)` directly on routing probabilities (also avoiding a Triton 3.0 `misaligned address` bug when `num_experts=2` on Go1).
- **Shared builder/network base (`base_a2c_builder.py`):** Factored `BaseMTBuilder`, `BaseContinuousA2CNetwork`, `TaskEmbedder`, and `MultiHeadLinear` out of 8 continuous A2C/PPO and GRPO builders (`~3,000` net lines removed across `networks/`).

---

## 4. PQN, FastTD3, Hydra Configs & Tooling

- **PQN throughput and correctness fixes:** Removed `if torch.isnan(obs).any():` from `QNetwork.forward()` (49 syncs/epoch), fixed stale observations, compounded `rewards_shaper`, cross-episode $Q(\lambda)$ bootstrapping leak, 16× slow epsilon decay, and `bf16` Q-value argmax precision loss (`mixed_precision: False`).
- **FastTD3 speedups and fixes:** Fixed `td3_simba_v2_builder.py` `Actor` reading critic hyperparameters, made `explore()` sync-free on GPU, vectorized 2D `scatter_add_` C51 projection, and added explicit `device` initialization on task embeddings.
- **Hydra config consolidation & Go1 fixes:** Consolidated 47 Meta-World PPO train YAMLs down to 24 inheriting from [`meta-world-mt-base-PPO.yaml`](../isaacgymenvs/cfg/train/meta-world-mt-base-PPO.yaml) and refactored Go1 task (`final_go1_*`) and train (`go1-PPO-base.yaml`) YAMLs onto Hydra inheritance; fixed broken `go1-PPO-clip-*` refs in `exec/go1_exps/`, `moore_a2c`/`mt_a2c_continuous`/`asymmetric_a2c` Go1 configs, `PCGrad`/`CAGrad` AOTAutograd `retain_graph=True` compatibility, and `CompositionalLayer` `out=1` fused-Adam stride alignment; added [`exec/ppo_exps/mt50-rand/mh_paco.sh`](../exec/ppo_exps/mt50-rand/mh_paco.sh).
- **WandB compatibility fixes:** Added a `wandb<0.16` GraphQL `ProbeServerSettings` shim and `entity=cfg.wandb_entity or None` handling in [`wandb_utils.py`](../isaacgymenvs/utils/wandb_utils.py).
