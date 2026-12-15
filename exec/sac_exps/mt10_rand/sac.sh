#!/bin/bash

num_envs=24576
horizon=1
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

# 128 gradient updates turns into 3 hours per run

for i in "${seeds[@]}"
do
	python isaacgymenvs/train.py \
	task_id=${task_id} \
	task_counts=${task_counts} \
	num_envs=${num_envs} \
	train.params.config.horizon=${horizon} \
	experiment=sac_vanilla_mt10_rand_seed_${i} \
	task=meta-world-v2 \
	train=meta-world-mt-SAC \
	fixed=False \
	seed=$i \
	record_videos=False \
	wandb_activate=False \
	wandb_project=IsaacGym \
	sim_device=cuda:2 \
	rl_device=cuda:2 \
	reward_scale=100 \
	termination_on_success=False \
	max_iterations=122071 \
	headless=True \
	gradient_steps_per_itr=4 \
	nstep=4
done
