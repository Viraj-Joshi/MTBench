#!/bin/bash

num_envs=24576
horizon=32
seeds=(42)

task_id=$(python -c 'print(str([4, 16, 17, 18, 28, 31, 38, 40, 48, 49]).replace(" ", ""))')
num_tasks=10
task_counts=$(python -c "
num_envs = ${num_envs}
num_tasks = ${num_tasks}
base_count = num_envs // num_tasks
remainder = num_envs % num_tasks
subgroup_counts = [base_count + 1] * remainder + [base_count] * (num_tasks - remainder)
task_counts = subgroup_counts
print(str(task_counts).replace(' ', ''))")

for i in "${seeds[@]}"
do
	cmd="python isaacgymenvs/train.py \
		task_id=${task_id} \
		task_counts=${task_counts} \
		num_envs=${num_envs} \
		train.params.config.horizon_length=${horizon} \
		task=meta-world-sapg-v2 \
		fixed=False \
		reward_scale=100 \
		termination_on_success=False \
		experiment=sapg_mt10\
		train=meta-world-mt-sapg-PPO \
		train.params.network.separate=True \
		train.params.network.actor.units=[256,128,64] \
		train.params.config.mixed_precision=False \
		train.params.config.policy_embedding_dim=16 \
		seed=$i \
		headless=True \
		wandb_activate=True \
		wandb_project=SAPG \
		sim_device=cuda:1 \
		rl_device=cuda:1 \
		record_videos=False \
		max_iterations=7500"
	echo $cmd
	$cmd
done