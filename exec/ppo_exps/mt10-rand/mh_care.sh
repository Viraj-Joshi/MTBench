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

t=$(( (1000000000 + (num_envs * horizon) - 1) / (num_envs * horizon) ))
for i in "${seeds[@]}"
do
	cmd="python isaacgymenvs/train.py \
		task_id=${task_id} \
		task_counts=${task_counts} \
		num_envs=${num_envs} \
		train.params.config.horizon_length=${horizon} \
		task=meta-world-v2 \
		fixed=False \
		reward_scale=100 \
		termination_on_success=False \
		experiment=05_11_mhppo_care_mt10_rand_envs_${num_envs}_seed_$i \
		train=meta-world-mt-care-PPO \
		train.params.network.encoder.multi_head=True \
		train.params.network.context_encoder.path_to_load_from=isaacgymenvs/metadata/task_embedding/roberta_small/metaworld-mt10.json \
		seed=$i \
		wandb_activate=True \
		wandb_project=IsaacGym \
		headless=True \
		sim_device=cuda:0 \
		rl_device=cuda:0 \
		record_videos=False \
		max_iterations=$t"
	echo $cmd
	$cmd
done
