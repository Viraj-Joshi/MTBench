import os
from typing import Dict, Tuple

import torch
import numpy as np
from gym import spaces

from isaacgym import gymutil, gymtorch, gymapi
from isaacgymenvs.utils.torch_jit_utils import to_torch
from isaacgymenvs.tasks.reward_utils import _gripper_caging_reward, tolerance, hamacher_product
from isaacgymenvs.utils.torch_jit_utils import tensor_clamp, to_torch


def create_envs(
        env, num_envs, spacing, num_per_row,
        franka_asset, franka_start_pose, franka_dof_props,
        table_asset, table_start_pose, table_stand_asset, table_stand_start_pose,
    ):
    self = env
    lower = gymapi.Vec3(-spacing, -spacing, 0.0)
    upper = gymapi.Vec3(spacing, spacing, spacing)

    # ---------------------- Load assets ----------------------
    asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../assets")
    cylinder_asset_file = "assets_v2/unified_objects/cylinder.xml"
    wall_asset_file = "assets_v2/unified_objects/push_wall.xml"

    # create cylinder asset
    cylinder_asset_options = gymapi.AssetOptions()
    cylinder_asset_options.fix_base_link = False
    cylinder_asset_options.disable_gravity = False
    cylinder_asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
    cylinder_asset = self.gym.load_asset(self.sim, asset_root, cylinder_asset_file, cylinder_asset_options )

    # create wall asset
    wall_asset_options = gymapi.AssetOptions()
    wall_asset_options.fix_base_link = True
    wall_asset_options.disable_gravity = False
    wall_asset = self.gym.load_asset(self.sim, asset_root, wall_asset_file, wall_asset_options )

    # define start pose for cylinder (will be reset later)
    cylinder_height = .04
    cylinder_start_pose = gymapi.Transform()
    cylinder_start_pose.p = gymapi.Vec3(.3, 0, self._table_surface_pos[2]+cylinder_height/2)
    cylinder_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

    # define start pose for wall (will NOT be reset)
    wall_height = .06
    wall_start_pose = gymapi.Transform()
    wall_start_pose.p = gymapi.Vec3(.15, 0, self._table_surface_pos[2]+wall_height/2)
    wall_start_pose.r = gymapi.Quat(0, 0, 0.7071068, 0.7071068 )
    
    
    # ---------------------- Compute aggregate size ----------------------
    num_franka_bodies = self.gym.get_asset_rigid_body_count(franka_asset)
    num_franka_shapes = self.gym.get_asset_rigid_shape_count(franka_asset)
    
    num_object_bodies = self.gym.get_asset_rigid_body_count(cylinder_asset) + self.gym.get_asset_rigid_body_count(wall_asset)
    num_object_shapes = self.gym.get_asset_rigid_shape_count(cylinder_asset) + self.gym.get_asset_rigid_shape_count(wall_asset)
    num_object_dofs = self.gym.get_asset_dof_count(cylinder_asset) + self.gym.get_asset_dof_count(wall_asset)
    
    max_agg_bodies = num_franka_bodies + num_object_bodies + 2
    max_agg_shapes = num_franka_shapes + num_object_shapes + 2

    print("num object bodies: ", num_object_bodies)
    print("num object dofs: ", num_object_dofs)
    
    # ---------------------- Define goals ----------------------
    # obj is used by cylinder, goal for target pos
    obj_low = (-.05, -.05, self._table_surface_pos[2]+cylinder_height/2)
    obj_high = (0, .05, self._table_surface_pos[2]+cylinder_height/2)

    goal_low =  (.19, -.05, self._table_surface_pos[2] + .05) # modified from meta-world in x due to franka reach limitation (cannot reach beyond .27)
    goal_high = (.23,  .05, self._table_surface_pos[2] + .25)

    # goal_space = spaces.Box(np.array(goal_low),np.array(goal_high))
    random_reset_space = spaces.Box(
        np.hstack((obj_low, goal_low)),
        np.hstack((obj_high, goal_high)),
    )
    
    
    # ---------------------- Create envs ----------------------
    envs = []
    frankas = []
    objects = []

    for i in range(num_envs):
        # create env instance
        env_ptr = self.gym.create_env(
            self.sim, lower, upper, num_per_row
        )

        # if self.aggregate_mode >= 3:
        #     self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

        franka_actor = self.gym.create_actor(env_ptr, franka_asset, franka_start_pose, "franka", i, 0, 0)
        self.gym.set_actor_dof_properties(env_ptr, franka_actor, franka_dof_props)

        if self.aggregate_mode == 2:
            self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

        if self.aggregate_mode == 1:
            self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)
        
        # Create cylinder
        cylinder_actor = self.gym.create_actor(env_ptr, cylinder_asset, cylinder_start_pose, "cylinder", i, -1, 0)

        # create wall
        wall_actor = self.gym.create_actor(env_ptr, wall_asset, wall_start_pose, "wall", i, -1, 0)
        
        # Create table
        table_actor = self.gym.create_actor(env_ptr, table_asset, table_start_pose, "table", i, 1, 0)
        table_stand_actor = self.gym.create_actor(env_ptr, table_stand_asset, table_stand_start_pose, "table_stand",
                                                    i, 1, 0)

        # if self.aggregate_mode > 0:
        #     self.gym.end_aggregate(env_ptr)

        envs.append(env_ptr)
        frankas.append(franka_actor)
        objects.append(cylinder_actor)

    # pass these to the main create envs fns
    num_task_actor = 2  # cylinder and wall
    num_task_dofs = num_object_dofs
    num_task_bodies = num_object_bodies
    return envs, frankas, objects, random_reset_space, num_task_actor, num_task_dofs, num_task_bodies


def compute_observations(env, env_ids):
    self = env
    
    multi_env_ids_int32 = (self.franka_actor_idx[env_ids]+1).flatten().to(dtype=torch.int32)
    obj_pos = self.root_state_tensor[multi_env_ids_int32,:3]
    obj_rot = self.root_state_tensor[multi_env_ids_int32,3:7]

    multi_env_ids_int32 = (self.franka_actor_idx[env_ids]+2).flatten().to(dtype=torch.int32)
    wall_pos = self.root_state_tensor[multi_env_ids_int32,:3]
    wall_rot = self.root_state_tensor[multi_env_ids_int32,3:7]
    
    return torch.cat([
        obj_pos,
        obj_rot,
        wall_pos,
        wall_rot
    ], dim=-1)


def compute_reward(
    reset_buf: torch.Tensor,
    progress_buf: torch.Tensor,
    actions: torch.Tensor,
    franka_dof_pos: torch.Tensor,
    franka_lfinger_pos: torch.Tensor,
    franka_rfinger_pos: torch.Tensor,
    max_episode_length: float,
    tcp_init: torch.Tensor,
    target_pos: torch.Tensor,
    object_states: torch.Tensor,
    obj_init_pos: torch.Tensor,
    last_rand_vecs: torch.Tensor,
    rigid_body_states: torch.Tensor,
    dof_state: torch.Tensor,
    rb_start_idx: torch.Tensor,
    dof_start_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    obj = object_states[:, 0:3]
    TARGET_RADIUS = 0.05

    tcp = (franka_lfinger_pos + franka_rfinger_pos) / 2
    obj_to_target = torch.norm(obj - target_pos, dim=-1)
    tcp_to_obj = torch.norm(obj - tcp, dim=-1)

    finger1_dof = franka_dof_pos[:, -2]
    finger2_dof = -franka_dof_pos[:, -1]
    tcp_opened = (finger1_dof - finger2_dof) / .08

    # Lift grasp target 3.5cm overhead while horizontally off-center (xy > 2.5cm) so the leading +X finger
    # clears the 4cm-tall cylinder from above instead of bulldozing it sideways into the wall;
    # smoothly drops to the exact cylinder center inside xy <= 2.5cm (strictly monotonic approach).
    xy_to_obj = torch.norm(tcp[:, :2] - obj[:, :2], dim=-1)
    hover_offset = 0.035 * torch.clamp((xy_to_obj - 0.025) / 0.035, 0.0, 1.0)
    grasp_target = obj.clone()
    grasp_target[:, 2] = obj[:, 2] + hover_offset

    object_grasped = _gripper_caging_reward(
        grasp_target,
        franka_lfinger_pos,
        franka_rfinger_pos,
        tcp,
        tcp_init,
        actions,
        obj_init_pos,
        object_reach_radius=0.01,
        obj_radius=0.015,
        pad_success_thresh=0.05,
        xz_thresh=0.005,
        medium_density=True
    )

    # Wall spans x in [0.14, 0.16], top at z = 1.117 (table 1.027 + 0.09); cylinder radius/half-height = 0.02.
    # Cylinder bottom clears wall right edge (0.16) at obj_x = 0.18; goal x spans [0.19, 0.23].
    # Smoothly release height requirements across x in [0.165, 0.190] so the cylinder clears the wall
    # and has zero upward pull anywhere inside goal_low.x..goal_high.x.
    past_wall_frac = torch.clamp((obj[:, 0] - 0.165) / 0.025, 0.0, 1.0)

    # Discourage knocking/pushing the unlifted cylinder forward into the wall before grasping
    # (if pushed to x ~ 0.10-0.12 on the table, open fingers collide with the wall and cannot grasp it).
    push_slip = torch.clamp(obj[:, 0] - obj_init_pos[:, 0] - 0.015, min=0.0)
    clean_grasp = object_grasped * torch.exp(-15.0 * push_slip)

    # Two-stage lift height bonus: strong immediate gradient off the table (first 4cm) plus
    # full gradient up to safe wall clearance (obj_init_z + 0.12 = 1.167, clearing wall top 1.117 + cyl 0.02).
    # Held at 1.0 past the wall so descending toward low goals (z ~ 1.077) is never penalized.
    dz = obj[:, 2] - obj_init_pos[:, 2]
    raw_height = 0.5 * torch.clamp(dz / 0.04, 0.0, 1.0) + 0.5 * torch.clamp(dz / 0.12, 0.0, 1.0)
    height_bonus = torch.maximum(raw_height, past_wall_frac)

    # Gate horizontal / target-reaching shaping before the wall until lifted safely above wall clearance.
    z_gate = torch.maximum(
        torch.clamp((dz - 0.02) / 0.09, 0.0, 1.0),
        past_wall_frac,
    )

    # Monotonic X progress across the wall + tight-bound 3D tolerance to the true target_pos
    # (inner bound 0.02 < TARGET_RADIUS=0.05 keeps gradient strong well inside the goal).
    x_span = torch.clamp(target_pos[:, 0] - obj_init_pos[:, 0], min=0.05)
    x_progress = torch.clamp((obj[:, 0] - obj_init_pos[:, 0]) / x_span, 0.0, 1.0)

    in_place_margin = torch.clamp(torch.norm(obj_init_pos - target_pos, dim=-1), min=0.05)
    in_place = tolerance(obj_to_target, bounds=(0.0, 0.02), margin=in_place_margin, sigmoid="long_tail")
    fine_place = tolerance(
        obj_to_target,
        bounds=(0.0, 0.015),
        margin=torch.full_like(obj_to_target, 0.08),
        sigmoid="gaussian",
    )

    lifted = (tcp_to_obj < 0.04) & (tcp_opened > 0.02) & (dz > 0.01)

    rewards = clean_grasp
    rewards = torch.where(
        lifted,
        object_grasped + 1.0 + 3.0 * height_bonus + z_gate * (2.0 * x_progress + 5.0 * in_place),
        rewards,
    ) * .01

    success = obj_to_target < TARGET_RADIUS
    rewards = torch.where(success, 40.0 + 5.0 * fine_place, rewards)

    # Compute resets
    reset_buf = torch.where((progress_buf >= max_episode_length - 1) | success, torch.ones_like(reset_buf), reset_buf)

    return rewards, reset_buf, success


def reset_env(env, tid, env_ids, random_reset_space):
    self = env
    
    last_rand_vecs = to_torch(np.random.uniform(
        random_reset_space.low,
        random_reset_space.high,
        size=(len(env_ids), random_reset_space.low.size),
    ).astype(np.float64), device=self.device)

    if torch.all(self.last_rand_vecs[env_ids]==0) and self.fixed:
        self.last_rand_vecs[env_ids] = last_rand_vecs
    elif not self.fixed:
        self.last_rand_vecs[env_ids] = last_rand_vecs

    self.target_pos[env_ids] = to_torch(self.last_rand_vecs[env_ids,3:],device=self.device)
    self.obj_init_pos[env_ids] =  to_torch(self.last_rand_vecs[env_ids,:3],device=self.device)

    # reset franka
    pos = tensor_clamp(
        self.franka_default_dof_pos[tid].unsqueeze(0) + self.reset_noise * (torch.rand((len(env_ids), self.num_franka_dofs), device=self.device) - 0.5),
        self.franka_dof_lower_limits, self.franka_dof_upper_limits)
    # Overwrite gripper init pos to open(no noise since these are always effort controlled)
    pos[:, -2:] = self.franka_default_dof_pos[tid][-2:]
    
    all_pos = torch.zeros((self.num_envs,self.num_franka_dofs), device=self.device)
    all_pos[env_ids,:] = pos

    reset_franka_dof_idx = self.franka_dof_idx.view(self.num_envs,self.num_franka_dofs).to(dtype=torch.long)
    self.dof_state[...,0].index_copy_(0,reset_franka_dof_idx[env_ids].flatten(),all_pos[env_ids].flatten())
    self.dof_state[...,1].index_copy_(0,reset_franka_dof_idx[env_ids].flatten(),torch.zeros_like(all_pos[env_ids]).flatten())

    self.franka_dof_pos[env_ids, :] = pos
    self.franka_dof_vel[env_ids, :] = torch.zeros_like(self.franka_dof_vel[env_ids])
    
    self.dof_targets_all.flatten().index_copy_(0,reset_franka_dof_idx[env_ids].flatten(),all_pos[env_ids].flatten())

    # reset effort control to 0
    self.effort_control_all.flatten().index_copy_(0,reset_franka_dof_idx[env_ids].flatten(),torch.zeros_like(self._effort_control[env_ids]).flatten())
    
    # reset object pose
    obj_multi_env_ids_int32 = (self.franka_actor_idx[env_ids]+1).flatten().to(dtype=torch.int32)
    self.root_state_tensor[obj_multi_env_ids_int32,:3] = self.obj_init_pos[env_ids]
    self.root_state_tensor[obj_multi_env_ids_int32,3:7] = to_torch([0,0,0,1],device=self.device)
    self.root_state_tensor[obj_multi_env_ids_int32,7:13] = to_torch([0,0,0,0,0,0],device=self.device)

    self.progress_buf[env_ids] = 0
    self.reset_buf[env_ids] = 0

    return self.franka_actor_idx[env_ids], obj_multi_env_ids_int32

