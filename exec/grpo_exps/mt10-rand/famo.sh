#!/bin/bash

num_envs=24576
horizon=150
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

t=$(( (1000000000 + (num_envs * horizon) - 1) / (num_envs * horizon) ))
for i in "${seeds[@]}"
do
	python isaacgymenvs/train.py \
	task_id=${task_id} \
	task_counts=${task_counts} \
	experiment=grpo_famo_mt10_rand_${num_envs}_seed_$i \
	num_envs=${num_envs} \
	train.params.config.horizon_length=${horizon} \
	task=meta-world-v2 \
	train=meta-world-mt-famo-GRPO \
	train.params.config.minibatch_size=38400 \
	fixed=False \
	seed=$i \
	wandb_activate=True \
	wandb_project=IsaacGym \
	sim_device=cuda:2 \
	rl_device=cuda:2 \
	reward_scale=100 \
	termination_on_success=False \
	max_iterations=$t \
        record_videos=False \
	headless=True
done
