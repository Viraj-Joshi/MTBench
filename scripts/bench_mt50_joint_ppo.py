"""Run the joint-control MTBench PPO benchmark from a configured Isaac Gym environment."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import runpy
import signal
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "isaacgymenvs" / "train.py"
HORIZON = 32
TASKS = (39, 43, 3, 11, 40, 18, 29, 38, 22, 32, 0, *(
    tid for tid in range(50) if tid not in (39, 43, 3, 11, 40, 18, 29, 38, 22, 32, 0)
))


def train_worker(overrides):
    import isaacgym
    from isaacgymenvs.learning.mt_a2c_agent import MTA2CAgent

    # Single-task sweeps need curves, and the multi-task run needs only its final checkpoint.
    if overrides[0] == "--no-checkpoints":
        MTA2CAgent.save = lambda self, filename: None
        overrides = overrides[1:]
    sys.argv = [str(TRAIN), *overrides]
    runpy.run_path(str(TRAIN), run_name="__main__")


def measurements(name, metric, frames_per_epoch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    event_dirs = sorted((ROOT / "runs").glob(f"{name}_*/summaries"))
    if not event_dirs:
        return []
    accumulator = EventAccumulator(str(event_dirs[-1]), size_guidance={"scalars": 0}).Reload()
    if metric not in accumulator.Tags()["scalars"]:
        return []
    return [(point.step * frames_per_epoch, point.value) for point in accumulator.Scalars(metric)]


def run_task(args, gpu, task_ids, seed, name):
    frames_per_epoch = args.num_envs * HORIZON
    epochs = (args.frames + frames_per_epoch - 1) // frames_per_epoch
    by_task, remainder = divmod(args.num_envs, len(task_ids))
    counts = [by_task + (i < remainder) for i, _ in enumerate(task_ids)]
    overrides = [
        "task_id=" + json.dumps(task_ids, separators=(",", ":")),
        "task_counts=" + json.dumps(counts, separators=(",", ":")),
        f"num_envs={args.num_envs}", f"seed={seed}", f"experiment={name}",
        "task=meta-world-v2", "task.env.controlMode=pd_joint_delta_pos",
        "task.enableCameraSensors=False", "task.sim.physx.max_gpu_contact_pairs=4194304",
        "train=meta-world-mt-asymmetric-PPO",
        f"train.params.config.horizon_length={HORIZON}",
        "train.params.config.save_frequency=0", f"train.params.config.save_best_after={epochs+1}",
        f"max_iterations={epochs}", "fixed=False", "reward_scale=100",
        "termination_on_success=False", "init_at_random_progress=True",
        "learn_task_embedding=False", "sim_device=cuda:0", "rl_device=cuda:0",
        "graphics_device_id=0", "headless=True", "record_videos=False", "wandb_activate=False",
    ]
    if args.multitask:
        overrides += ["train.params.config.learning_rate=1e-3", "train.params.config.lr_schedule=fixed"]
    else:
        overrides.insert(0, "--no-checkpoints")
    metric = "Episode/average_task_success_rate" if args.multitask else f"Episode/task_{task_ids[0]}_success"
    with (args.output / f"{name}.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--train-worker", *overrides],
            cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        stopped = False
        while True:
            try:
                process.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                pass
            if not args.multitask:
                recent = measurements(name, metric, frames_per_epoch)[-5:]
                if len(recent) == 5 and recent[0][0] >= 100_000_000 and all(v >= .99 for _, v in recent):
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait()
                    stopped = True
                    break
    curve = measurements(name, metric, frames_per_epoch)
    return {
        "name": name, "seed": seed, "task_ids": task_ids, "gpu": gpu,
        "status": "early_99" if stopped else "completed" if process.returncode == 0 else "failed",
        "returncode": process.returncode,
        "last_frames": curve[-1][0] if curve else None,
        "last_success": curve[-1][1] if curve else None,
        "peak_success": max((v for _, v in curve), default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, required=True, help="GPU IDs reserved for the sweep.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[43, 44])
    parser.add_argument("--tasks", nargs="+", type=int, choices=range(50), default=TASKS)
    parser.add_argument("--multitask", action="store_true", help="Train one policy per seed at fixed LR 1e-3.")
    parser.add_argument("--num-envs", type=int, default=24576)
    parser.add_argument("--frames", type=int, help="Default is 500M per single task or 3B for multitask.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "mt50_joint_benchmark")
    args = parser.parse_args()
    if args.frames is None:
        args.frames = 3_000_000_000 if args.multitask else 500_000_000
    if args.num_envs <= 0 or args.num_envs % 1024 or args.frames <= 0:
        parser.error("--num-envs must be a positive multiple of 1024 and --frames must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    results = args.output / "results.jsonl"
    completed = set()
    if results.exists():
        with results.open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["status"] in {"completed", "early_99"}:
                    completed.add(row["name"])

    jobs = queue.Queue()
    groups = [list(dict.fromkeys(args.tasks))] if args.multitask else [[tid] for tid in dict.fromkeys(args.tasks)]
    for task_ids in groups:
        if args.multitask:
            label = "mt50" if len(task_ids) == 50 else "mt" + "_".join(map(str, task_ids))
        else:
            label = f"t{task_ids[0]}"
        for seed in dict.fromkeys(args.seeds):
            name = f"joint_ppo_{label}_{args.num_envs}env_{args.frames}f_s{seed}"
            if name not in completed:
                jobs.put((task_ids, seed, name))
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                tasks, seed, name = jobs.get_nowait()
            except queue.Empty:
                return
            print(f"GPU {gpu} starting {name}", flush=True)
            result = run_task(args, gpu, tasks, seed, name)
            with lock, results.open("a") as handle:
                handle.write(json.dumps(result) + "\n")
                print(json.dumps(result), flush=True)

    with ThreadPoolExecutor() as pool:
        list(pool.map(worker, dict.fromkeys(args.gpus)))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    if len(sys.argv) > 1 and sys.argv[1] == "--train-worker":
        train_worker(sys.argv[2:])
    else:
        main()
