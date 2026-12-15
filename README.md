# MTBench: Benchmarking Massively Parallelized Multi-Task Reinforcement Learning for Robotics Tasks

[Paper](https://openreview.net/forum?id=z0MM0y20I2) (RLC 2025)

Multi-task Reinforcement Learning (MTRL) has emerged as a critical training paradigm for applying reinforcement learning (RL) to a set of complex real-world robotic tasks, which demands a generalizable and robust policy. At the same time, massively parallelized training has gained popularity, not only for significantly accelerating data collection through GPU-accelerated simulation but also for enabling diverse data collection across multiple tasks by simulating heterogeneous scenes in parallel. However, existing MTRL research has largely been limited to off-policy methods like SAC in the low-parallelization regime. MTRL could capitalize on the higher asymptotic performance of on-policy algorithms, whose batches require data from the current policy, and as a result, take advantage of massive parallelization offered by GPU-accelerated simulation. To bridge this gap, we introduce a massively parallelized Multi-Task Benchmark for robotics (MTBench), an open-sourced benchmark featuring a broad distribution of 50 manipulation tasks and 20 locomotion tasks, implemented using the GPU-accelerated simulator IsaacGym. MTBench also includes four base RL algorithms combined with seven state-of-the-art MTRL algorithms and architectures, providing a unified framework for evaluating their performance. Our extensive experiments highlight the superior speed of evaluating MTRL approaches using MTBench, while also uncovering unique challenges that arise from combining massive parallelism with MTRL. 

## Updates

* [November 28, 2026] **~3× faster end-to-end MT50 PPO training — 1B frames of a standard, PPO training run in ~1.5 hours on a single RTX A5500** @ `24,576` parallel envs: 
    * **MT50 runs at ~179k total FPS** (~215k sim FPS, ~1.55 hrs/1B frames)
    * **MT10 at ~224k total FPS** (~286k sim FPS, ~1.24 hrs/1B frames). 
    * Wall-clock gain driven by `torch.compile`-fusing all 50 Meta-World obs/reward functions and parallelizing per-task normalization — see [docs/SPEEDUPS.md](docs/SPEEDUPS.md) for the full breakdown (including multi-head CARE/MOORE/PaCo, Soft-Mod, FastTD3, and PQN changes).
* [April 19, 2026] Update reward functions of 8 tasks previously stuck at 0% success to
    * Assembly: ~99% success (100M frames)
    * Box Close: ~99% success (100M frames)
    * Disassembly: ~97% success (150M frames)
    * Stick Pull: ~90% success (200M frames)
    * Stick Push: ~95% (200M frames)
    * Pick Place Wall: ~85% success (100M frames)
    * Push Wall: ~95% (200M frames)
    * Shelf Place: ~95% (150M frames)
* [March 25, 2026] 
    * Update the reward function for Meta-World Door Open task to be solvable at 100% success with PPO. Changing this reward function has invalidated results from the paper, so if you use this, be sure to re-run your baselines!
    * Removed wandb_utils.py from gitignore. 
* [February 3rd, 2026] Simplify Asymmetric Critic implementation and use batched matrix multiplication for the task heads
* [Aug 15th, 2025] Add FastTD3 + SimbaV2, BRO, Asymmetric Critic

## Installation ⚙️

### 1. Conda Environment Setup (Python 3.8 + PyTorch 2.4 / CUDA 12.1)

Create a Python 3.8 conda environment (required by Isaac Gym Preview 4) with PyTorch 2.4 (`cu121`) + Triton 3.0 for `torch.compile` support:

```bash
conda create -n mtbench python=3.8 -y
conda activate mtbench

# PyTorch 2.4.1 (CUDA 12.1) + Triton + Ninja (for gymtorch C++ extension)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install triton==3.0.0 ninja
```

### 2. Install Isaac Gym Preview 4

Download the Isaac Gym Preview 4 release from the [website](https://developer.nvidia.com/isaac-gym), extract it, and install its Python package into the `mtbench` environment:

```bash
cd /path/to/isaacgym/python
pip install -e .
```

Ensure that Isaac Gym works on your system by running one of the examples from `python/examples`, such as `joint_monkey.py`. Follow the troubleshooting steps in the Isaac Gym Preview 4 docs if you encounter driver or Vulkan issues.

### 3. Install MTBench

Once Isaac Gym is installed and samples work within your conda environment, install this repo and its dependencies:

```bash
cd /path/to/MTBench
pip install -e .
pip install "wandb<0.16.0" skrl moviepy rl-games==1.6.5 hydra-core==1.3.2 omegaconf==2.3.0
```

> [!WARNING]
> Don't skip pinning `"wandb<0.16.0"`, otherwise WandB plots will have a broken x-axis and print warnings about resuming past runs.

### 4. Runtime Environment Variables

Add the conda environment's `lib` directory (for `libpython3.8.so`) and `nvidia-cuda-nvrtc` library path to `LD_LIBRARY_PATH`, and enable PyTorch Inductor's on-disk cache so repeat `torch.compile` startups drop from ~2 min to ~30s:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.8/site-packages/nvidia/cuda_nvrtc/lib:$LD_LIBRARY_PATH"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
```

`FrankaBaseEnvV2` enables `torch.compile` over the fused 50-task observation + reward pass by default (`task.env.useTorchCompile=True`). Pass `task.env.useTorchCompile=False` if you want instant eager startup during debugging.

## Basic Structure
```
MTBench/
├── assets
│   ├── assets_v2/
│       ├── unified_objects/            # Meta-World assets
|   ├──urdf
│       ├── franka_description/         # franka robot assets
|       ├── go1/                        # go1 assets 
├── exec/                               # Bash scripts to run experiments
├── isaacgymenvs/
│   ├── cfg/                            # Hydra configs for tasks and training (PPO configs inherit from meta-world-mt-base-PPO.yaml)
│   ├── learning/                       # RLGames MTRL algorithms and approaches
│       ├── networks/                   # MTRL architectures (shared base_a2c_builder.py + architecture notes in networks/README.md)
│   ├── tasks/                
│       ├── franka/                     
│           ├── vec_task/               
│               ├── franka_base.py          # Meta-World base class
│               ├── task_fns/               # Meta-World task functions
│       ├── locomotion/                 
│           ├── legged_base.py          # Parkour base class
│           ├── set_terrains/           # Parkour curriculum
|   ├── train.py                        # Entry point for training and evaluation
├── scripts/                            # Scripts for visualization
``` 

## Environments 🌍

| Environment | Reference | Location |
|-------------|-------------|-------------|
| Meta-World  | https://arxiv.org/abs/1910.10897 | [franka_base.py](isaacgymenvs/tasks/franka/vec_task/franka_base.py) |
| Parkour | https://arxiv.org/abs/2411.01775 |  [legged_base.py](isaacgymenvs/tasks/locomotion/legged_base.py)


In this repo, we provide two task sets, Meta-World and Parkour, which have base classes `franka_base.py` and `legged_base.py` respectively. All tasks are defined on top of these base classes and are located in the `isaacgymenvs/tasks/franka` and  `isaacgymenvs/tasks/locomotion`folders. 

To add a new task to Meta-World, add it to the task id to task map in `isaacgymenvs/tasks/franka/vec_task/franka_base.py` and implement the task with the required functions (`create_envs`, `compute_observations`, `compute_reward`, and `reset_env`) in a new file in the `task_fns` folder. 


## MTRL Approaches 🐙

### MT-PPO
| Approach | Reference | Location |
|-------------|-------------|-------------|
| Vanilla  | -      | [MTA2CAgent](isaacgymenvs/learning/mt_a2c_agent.py#L58)
| Asymmetric (Multi Head) Critic  | -      | [AsymmetricA2CBuilder](isaacgymenvs/learning/networks/asymmetric_a2c_builder.py#L8)
| Asymmetric Depth Critic | - | [AsymmetricDepthA2CBuilder](isaacgymenvs/learning/networks/asymmetric_depth_a2c_builder.py)
| BRO | https://arxiv.org/abs/2405.16158 | [BROA2CBuilder](isaacgymenvs/learning/networks/bro_a2c_builder.py)
| SimbaV2 | https://arxiv.org/abs/2502.15280 | [SimbaV2A2CBuilder](isaacgymenvs/learning/networks/simba_v2_a2c_builder.py)
| PCGrad  | https://arxiv.org/abs/2001.06782 | [PCGradA2CAgent](isaacgymenvs/learning/mt_a2c_agent.py#L542)
| CAGrad  | https://arxiv.org/abs/2110.14048       | [CAGradA2CAgent](isaacgymenvs/learning/mt_a2c_agent.py#L573)
| FAMO    | https://arxiv.org/abs/2306.03792       | [FAMOA2CAgent](isaacgymenvs/learning/mt_a2c_agent.py#L632)
| Soft-Modularization  | https://arxiv.org/abs/2003.13661 | [SoftModularizedA2CBuilder](isaacgymenvs/learning/networks/soft_modularization_a2c_builder.py)
| CARE  | https://arxiv.org/abs/2102.06177 | [CAREA2CBuilder](isaacgymenvs/learning/networks/care_a2c_builder.py)
| PaCo  | https://arxiv.org/abs/2210.11653  | [PACOA2CBuilder](isaacgymenvs/learning/networks/paco_a2c_builder.py) ([notes](isaacgymenvs/learning/networks/PACO_README.md))
| MOORE  | https://arxiv.org/abs/2311.11385 | [MOOREA2CBuilder](isaacgymenvs/learning/networks/moore_a2c_builder.py)

### MT-SAC
| Approach | Reference | Location |
|-------------|-------------|-------------|
| Vanilla  | -      | [MTSACAgent](isaacgymenvs/learning/mt_sac_agent.py#L22)

### MT-PQN
| Approach | Reference | Location |
|-------------|-------------|-------------|
| PQN | https://arxiv.org/abs/2407.04811 | [Algorithm](isaacgymenvs/learning/pqn_agent.py#L17); [Architecture](isaacgymenvs/learning/networks/pq_builder.py) |

### MT-FastTD3
| Approach | Reference | Location |
|-------------|-------------|-------------|
| FastTD3 | https://arxiv.org/abs/2505.22642 | [FastTD3Agent](isaacgymenvs/learning/td3_agent.py#L24); [MLP](isaacgymenvs/learning/networks/td3_builder.py) / [SimbaV2](isaacgymenvs/learning/networks/td3_simba_v2_builder.py) |

### MT-GRPO
| Approach | Reference | Location |
|-------------|-------------|-------------|
| GRPO | https://arxiv.org/abs/2402.03300 | [MTGRPOAgent](isaacgymenvs/learning/grpo_agent.py#L46); [GRPOBuilder](isaacgymenvs/learning/networks/grpo_builder.py) |

## Extending the Benchmark 📝
- **New MTRL algorithms:** Add an agent in `isaacgymenvs/learning/` and register it in `isaacgymenvs/train.py`.
- **New MTRL architectures:** Subclass `BaseMTBuilder` and `BaseContinuousA2CNetwork` from [base_a2c_builder.py](isaacgymenvs/learning/networks/base_a2c_builder.py) in `isaacgymenvs/learning/networks/` and register it in `isaacgymenvs/train.py`. See [networks/README.md](isaacgymenvs/learning/networks/README.md) for the builder/network interface and optimization notes.

## Training 📈

All experimental results are reproducible from the bash scripts in `exec/`, organized by algorithm/domain (`ppo_exps/`, `go1_exps/`, `fast_td3_exps/`, `pqn_exps/`, `grpo_exps/`, `sac_exps/`) and benchmark suite (`mt10-rand/`, `mt50-rand/`, `easy/`, `hard/`, `hard_cl/`). To reproduce any PPO MTRL approach `x` in evaluation setting `y`, run:

```bash
bash exec/ppo_exps/y/x.sh
```

Shared PPO hyperparameters live in [meta-world-mt-base-PPO.yaml](isaacgymenvs/cfg/train/meta-world-mt-base-PPO.yaml); individual algorithm configs inherit from it via Hydra `defaults:`, and variant toggles (such as `multi_head=True`, `learn_task_embedding=True`, or critic widths) are passed as CLI overrides in the `exec/` scripts (e.g. `exec/ppo_exps/mt50-rand/mh_paco.sh`, `mh_care.sh`, `mh_moore.sh`).

## Don't like RLGames?

Instantiate the domain of your choice with the below Gym wrapper and use your own learning algorithm. Code adapted from FastTD3

```python
class MTBenchEnv:
    def __init__(
        self,
        task_name: str,
        device_id: int,
        num_envs: int,
        seed: int,
    ):
        def get_task_counts(task_name):
            num_tasks = 10 if task_name == "meta-world-v2-mt10" else 50
            base_count = num_envs // num_tasks
            remainder = num_envs % num_tasks
            subgroup_counts = [base_count + 1] * remainder + [base_count] * (num_tasks - remainder)
            return subgroup_counts

        task_config = MTBENCH_MW2_CONFIG.copy()
        if task_name == "meta-world-v2-mt10":
            self.num_tasks = 10
            task_config["env"]["tasks"] = [4, 16, 17, 18, 28, 31, 38, 40, 48, 49]
            task_config["env"]["taskEnvCount"] = get_task_counts(task_name)
        elif task_name == "meta-world-v2-mt50":
            self.num_tasks = 50
            task_config["env"]["tasks"] = list(range(self.num_tasks))
            task_config["env"]["taskEnvCount"] = get_task_counts(task_name)
        else:
            # add your own mix of tasks

        task_config["env"]["numEnvs"] = num_envs
        task_config["env"]["numObservations"] = 39 + self.num_tasks
        task_config["env"]["seed"] = seed

        env_cfg = {"task": task_config}
        env_cfg = OmegaConf.create(env_cfg)

        self.env = isaacgymenvs.make(
            task=env_cfg.task.name,
            num_envs=num_envs,
            sim_device=f"cuda:{device_id}",
            rl_device=f"cuda:{device_id}",
            seed=seed,
            headless=True,
            cfg=env_cfg,
        )

        self.num_envs = num_envs
        self.num_obs = self.env.observation_space.shape[0]
        self.num_actions = self.env.action_space.shape[0]
        self.max_episode_steps = self.env.max_episode_length

    def reset(self) -> torch.Tensor:
        """Reset the environment."""
        with torch.no_grad():
            self.env.reset_idx(torch.arange(self.num_envs, device=self.env.device))
            self.env.cumulatives["rewards"][:] = 0
            self.env.cumulatives["success"][:] = 0
            obs_dict = self.env.reset()
            return obs_dict["obs"].detach()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step the environment."""
        with torch.no_grad():
            obs_dict, rew, dones, infos = self.env.step(actions.detach())
            return obs_dict["obs"].detach(), rew.detach(), dones.detach(), infos
```

### Loading trained models // Checkpoints

Checkpoints are saved in the folder `runs/EXPERIMENT_NAME/nn` where `EXPERIMENT_NAME`
defaults to the task name, but can also be overridden via the `experiment` argument.

To load a trained checkpoint and continue training, use the `checkpoint` argument:

```bash
python train.py task=meta-world-v2 checkpoint=runs/x/nn/x.pth
```

To load a trained checkpoint and only perform inference (no training), pass `test=True`
as an argument, along with the checkpoint name. To avoid rendering overhead, you may
also want to run with fewer environments using `num_envs=64`:

```bash
python train.py task=meta-world-v2 checkpoint=runs/x/nn/x.pth test=True num_envs=64
```

### Configuration and command line arguments

We use [Hydra](https://hydra.cc/docs/intro/) to manage the config. Note that this has some
differences from previous incarnations in older versions of Isaac Gym.

Key arguments to the `train.py` script are:

* `task=TASK` - selects which task to use. Any of `meta-world-v2`, `go1-benchmark` (these correspond to the config for each environment in the folder `isaacgymenvs/cfg/task`)
* `train=TRAIN` - selects which training config to use.
* `task_id` - selects which task IDs to use for training. This is a comma-separated list of integers, e.g. `task_id=[5,8,1]` will layout tasks 5,8, and 1 in that order. The number of task ids must match the number of task counts specified in `task_counts`.
* `task_counts` - an array of integers that specifies how many environments to use for each task. For example, `task_counts=[512, 512, 512, ... ]` will use 512 environments for each of the first three tasks. The number of task counts must match the number of tasks specified in `task_id`. 
* `num_envs=NUM_ENVS` - the number of total parallel environments to use and must match the sum of the task counts specified in `task_counts`. For example, if you have 10 tasks with 512 environments each, you would set `num_envs=5120`.
* `seed=SEED` - sets a seed value for randomizations, and overrides the default seed set up in the task config
* `sim_device=SIM_DEVICE_TYPE` - Device used for physics simulation. Set to `cuda:0` (default) to use GPU and to `cpu` for CPU. Follows PyTorch-like device syntax.
* `rl_device=RL_DEVICE` - Which device / ID to use for the RL algorithm. Defaults to `cuda:0`, and also follows PyTorch-like device syntax.
* `graphics_device_id=GRAPHICS_DEVICE_ID` - Which Vulkan graphics device ID to use for rendering. Defaults to 0. **Note** - this may be different from CUDA device ID, and does **not** follow PyTorch-like device syntax.
* `pipeline=PIPELINE` - Which API pipeline to use. Defaults to `gpu`, can also set to `cpu`. When using the `gpu` pipeline, all data stays on the GPU and everything runs as fast as possible. When using the `cpu` pipeline, simulation can run on either CPU or GPU, depending on the `sim_device` setting, but a copy of the data is always made on the CPU at every step.
* `test=TEST`- If set to `True`, only runs inference on the policy and does not do any training.
* `checkpoint=CHECKPOINT_PATH` - Set to path to the checkpoint to load for training or testing.
* `headless=HEADLESS` - Whether to run in headless mode.
* `experiment=EXPERIMENT` - Sets the name of the experiment.
* `max_iterations=MAX_ITERATIONS` - Sets how many iterations to run for.
* `exempted_tasks=[]` - an optional list of task ids that does not randomize the start step count per env. We find that it improves performance, so we always randomize the starting step count per env.

Hydra also allows setting variables inside config files directly as command line arguments. As an example, to set the discount rate for a rl_games training run, you can use `train.params.config.gamma=0.999`. Similarly, variables in task configs can also be set. For example, `task.env.enableDebugVis=True`.

#### Hydra Notes

Default values for each of these are found in the `isaacgymenvs/cfg/config.yaml` file.

The way that the `task` and `train` portions of the config works are through the use of config groups.
You can learn more about how these work [here](https://hydra.cc/docs/tutorials/structured_config/config_groups/)
The actual configs for `task` are in `isaacgymenvs/cfg/task/<TASK>.yaml` and for train in `isaacgymenvs/cfg/train/<TRAIN>.yaml`.

In some places in the config you will find other variables referenced (for example,
 `num_actors: ${....task.env.numEnvs}`). Each `.` represents going one level up in the config hierarchy.
 This is documented fully [here](https://omegaconf.readthedocs.io/en/latest/usage.html#variable-interpolation).

## WandB support

The latest version of wandb will result in a bugged x axis. Do not use it!

You can run [WandB](https://wandb.ai/) with Isaac Gym Envs by setting `wandb_activate=True` flag from the command line. You can set the group, name, entity, and project for the run by setting the `wandb_group`, `wandb_name`, `wandb_entity` and `wandb_project` set.

## Capture videos during training

Videos of the agents gameplay during training can be toggled by the `record_videos=True` flag and are uploaded to WandB automatically.


## Citing

Please cite this work as:

```
@inproceedings{
    joshi2025benchmarking,
    title={Benchmarking Massively Parallelized Multi-Task Reinforcement Learning for Robotics Tasks},
    author={Viraj Joshi and Zifan Xu and Bo Liu and Peter Stone and Amy Zhang},
    booktitle={Reinforcement Learning Conference},
    year={2025},
    url={https://openreview.net/forum?id=z0MM0y20I2}
}
```
