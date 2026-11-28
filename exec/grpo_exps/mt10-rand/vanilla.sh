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
	experiment=05_26_grpo_vanilla_mt10_rand_envs_${num_envs}_seed_$i \
	num_envs=${num_envs} \
	train.params.config.horizon_length=${horizon} \
	task=meta-world-v2 \
	train=meta-world-mt-vanilla-GRPO \
	train.params.network.mlp.units=[256,128,64] \
	train.params.config.minibatch_size=38400 \
	fixed=False \
	seed=$i \
	record_videos=False \
	wandb_activate=True \
	wandb_project=IsaacGym \
	sim_device=cuda:0 \
	rl_device=cuda:0 \
	reward_scale=100 \
	termination_on_success=False \
	max_iterations=$t \
	headless=True
done
