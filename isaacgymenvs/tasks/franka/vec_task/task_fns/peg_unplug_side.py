import os
from typing import Tuple

import numpy as np
import torch
from gym import spaces
from isaacgym import gymapi

from isaacgymenvs.tasks.reward_utils import tolerance
from isaacgymenvs.utils.torch_jit_utils import quat_apply, quat_rotate_inverse, tensor_clamp, to_torch


# Keep Meta-World's socket placement, local plug offset, and opening direction.
PLUG_OFFSET = (0.044, 0.0, 0.131)
SOCKET_AXIS = (1.0, 0.0, 0.0)
SOCKET_LOW = (0.0, 0.15, -0.001)
SOCKET_HIGH = (0.20, 0.25, 0.001)
GRIP_OFFSET = (0.032, 0.0, 0.0)  # Plug frame, centered on the exposed handle.
# Upstream's target is 15 cm from the plug root, 11 cm from its measured tip.
OUTWARD_TRAVEL = 0.11
PRONG_CENTER = (-0.035, 0.0, 0.0)
PRONG_HALF_SIZE = (0.029, 0.015, 0.020)
SOCKET_FACE_X = 0.025
EXIT_CLEARANCE = 0.003
SEATED_DEPTH = (
    SOCKET_FACE_X + EXIT_CLEARANCE - (PLUG_OFFSET[0] + PRONG_CENTER[0] - PRONG_HALF_SIZE[0])
)
SUCCESS_RADIUS = 0.07
SOCKET_ROTATION = (0.0, 0.0, -0.7071067811865476, 0.7071067811865476)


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
    plug_asset_file = "assets_v2/unified_objects/plug.xml"
    plug_wall_asset_file = "assets_v2/unified_objects/plug_wall.xml"

    # load plug asset
    plug_asset_options = gymapi.AssetOptions()
    plug_asset_options.fix_base_link = False
    plug_asset_options.disable_gravity = False
    plug_asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
    plug_asset_options.replace_cylinder_with_capsule = True
    plug_asset = self.gym.load_asset(self.sim, asset_root, plug_asset_file, plug_asset_options)

    # load plug_wall asset
    plug_wall_asset_options = gymapi.AssetOptions()
    plug_wall_asset_options.fix_base_link = True
    plug_wall_asset_options.disable_gravity = False
    plug_wall_asset = self.gym.load_asset(self.sim, asset_root, plug_wall_asset_file, plug_wall_asset_options )

    # Use a valid seated pose during actor creation as well as episode resets.
    table_origin = np.array((0.0, 0.0, self._table_surface_pos[2]))
    low = table_origin + np.array(SOCKET_LOW)
    high = table_origin + np.array(SOCKET_HIGH)
    socket_origin = (low + high) / 2
    plug_wall_start_pose = gymapi.Transform()
    plug_wall_start_pose.p = gymapi.Vec3(*socket_origin)
    plug_wall_start_pose.r = gymapi.Quat(*SOCKET_ROTATION)
    plug_start_pose = gymapi.Transform()
    plug_start_pose.p = plug_wall_start_pose.p + plug_wall_start_pose.r.rotate(gymapi.Vec3(*PLUG_OFFSET))
    plug_start_pose.r = plug_wall_start_pose.r

    # ---------------------- Compute aggregate size ----------------------
    num_franka_bodies = self.gym.get_asset_rigid_body_count(franka_asset)
    num_franka_shapes = self.gym.get_asset_rigid_shape_count(franka_asset)
    
    num_object_bodies = self.gym.get_asset_rigid_body_count(plug_asset) + self.gym.get_asset_rigid_body_count(plug_wall_asset)
    num_object_shapes = self.gym.get_asset_rigid_shape_count(plug_asset) + self.gym.get_asset_rigid_shape_count(plug_wall_asset)
    num_object_dofs = self.gym.get_asset_dof_count(plug_asset) + self.gym.get_asset_dof_count(plug_wall_asset)
    
    max_agg_bodies = num_franka_bodies + num_object_bodies + 2
    max_agg_shapes = num_franka_shapes + num_object_shapes + 2

    print("num object bodies: ", num_object_bodies)
    print("num object dofs: ", num_object_dofs)
    
    # ---------------------- Define goals ----------------------
    random_reset_space = spaces.Box(
        low=np.concatenate((low, np.zeros(3))),
        high=np.concatenate((high, np.zeros(3))),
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
        
        # create plug
        plug_pose = plug_start_pose
        plug_actor = self.gym.create_actor(env_ptr, plug_asset, plug_pose, "plug", i, -1, 0)
        self.gym.set_rigid_body_color(env_ptr, plug_actor, 0, gymapi.MESH_VISUAL, gymapi.Vec3(0.3, 1, 0.3))

        # create plug goal
        plug_wall_actor = self.gym.create_actor(env_ptr, plug_wall_asset, plug_wall_start_pose, "plug_wall", i, -1, 0)
        
        # Create table
        table_actor = self.gym.create_actor(env_ptr, table_asset, table_start_pose, "table", i, 1, 0)
        table_stand_actor = self.gym.create_actor(env_ptr, table_stand_asset, table_stand_start_pose, "table_stand",
                                                    i, 1, 0)

        # if self.aggregate_mode > 0:
        #     self.gym.end_aggregate(env_ptr)

        envs.append(env_ptr)
        frankas.append(franka_actor)
        objects.append(plug_actor)

    # pass these to the main create envs fns
    num_task_actor = 2  # plug and plug wall
    num_task_dofs = num_object_dofs
    num_task_bodies = num_object_bodies
    return envs, frankas, objects, random_reset_space, num_task_actor, num_task_dofs, num_task_bodies


def compute_observations(env, env_ids):
    plug_idx = (env.franka_actor_idx[env_ids] + 1).long()
    socket_idx = plug_idx + 1
    plug = env.root_state_tensor[plug_idx, :7]
    grip_offset = plug.new_tensor(GRIP_OFFSET).expand_as(plug[:, :3])
    grip_pos = plug[:, :3] + quat_apply(plug[:, 3:7], grip_offset)
    return torch.cat((grip_pos, plug[:, 3:7], env.root_state_tensor[socket_idx, :7]), dim=-1)


def compute_reward(
    reset_buf: torch.Tensor,
    progress_buf: torch.Tensor,
    actions: torch.Tensor,
    franka_dof_pos: torch.Tensor,
    franka_lfinger_pos: torch.Tensor,
    franka_rfinger_pos: torch.Tensor,
    max_episode_length: float,
    init_tcp: torch.Tensor,
    target_pos: torch.Tensor,
    object_states: torch.Tensor,
    obj_init_pos: torch.Tensor,
    last_rand_vecs: torch.Tensor,
    rigid_body_states: torch.Tensor,
    dof_state: torch.Tensor,
    rb_start_idx: torch.Tensor,
    dof_start_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grip_pos = object_states[:, :3]
    tcp = (franka_lfinger_pos + franka_rfinger_pos) * 0.5
    reach = tolerance(
        torch.linalg.vector_norm(grip_pos - tcp, dim=-1),
        bounds=(0.0, 0.015),
        margin=torch.linalg.vector_norm(obj_init_pos - init_tcp, dim=-1).clamp_min(0.05),
        sigmoid="long_tail",
    )

    # Grasp along the actual finger separation axis under joint control.
    pad_span = franka_rfinger_pos - franka_lfinger_pos
    pad_gap = torch.linalg.vector_norm(pad_span, dim=-1)
    pad_axis = pad_span / pad_gap.clamp_min(1e-6).unsqueeze(-1)
    offset = grip_pos - tcp
    lateral = (offset * pad_axis).sum(dim=-1)
    transverse = torch.linalg.vector_norm(offset - lateral.unsqueeze(-1) * pad_axis, dim=-1)
    near_center = tolerance(transverse, bounds=(0.0, 0.01), margin=torch.full_like(transverse, 0.04), sigmoid="long_tail")
    straddles = tolerance(
        (pad_gap * 0.5 - lateral.abs()),
        bounds=(0.015, 0.038),
        margin=torch.full_like(pad_gap, 0.02),
        sigmoid="long_tail",
    )
    closing = (-actions[:, -1]).clamp(0.0, 1.0)
    grasp = near_center * straddles * closing

    # Project the prong onto the actual socket axis and test its inner edge.
    # This works in the socket frame regardless of its orientation on the table.
    socket_axis = grip_pos.new_tensor(SOCKET_AXIS).expand_as(grip_pos)
    outward = quat_apply(object_states[:, 10:14], socket_axis)
    outward_in_plug = quat_rotate_inverse(object_states[:, 3:7], outward)
    center_from_grip = grip_pos.new_tensor(PRONG_CENTER) - grip_pos.new_tensor(GRIP_OFFSET)
    center_from_socket = (outward * (grip_pos - object_states[:, 7:10])).sum(dim=-1)
    prong_center = center_from_socket + (outward_in_plug * center_from_grip).sum(dim=-1)
    extent = (outward_in_plug.abs() * grip_pos.new_tensor(PRONG_HALF_SIZE)).sum(dim=-1)
    overlap = SOCKET_FACE_X + EXIT_CLEARANCE - (prong_center - extent)
    progress = (1.0 - overlap / SEATED_DEPTH).clamp(0.0, 1.0)

    displacement = grip_pos - obj_init_pos
    axial = (displacement * outward).sum(dim=-1, keepdim=True)
    off_axis = torch.linalg.vector_norm(displacement - axial * outward, dim=-1)
    aligned = tolerance(off_axis, bounds=(0.0, 0.025), margin=torch.full_like(off_axis, 0.05), sigmoid="long_tail")
    reward = (reach + 2.5 * grasp + 6.0 * progress * aligned) * 0.01

    in_goal = torch.linalg.vector_norm(grip_pos - target_pos, dim=-1) <= SUCCESS_RADIUS
    success = (overlap <= 0.0) & in_goal
    reward = torch.where(success, 10.0, reward)
    reset_buf = torch.logical_or(success, progress_buf >= max_episode_length - 1).to(reset_buf.dtype)
    return reward, reset_buf, success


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

    socket_pos = self.last_rand_vecs[env_ids, :3]
    rotation = socket_pos.new_tensor(SOCKET_ROTATION).expand(len(env_ids), 4)
    plug_offset = socket_pos.new_tensor(PLUG_OFFSET).expand_as(socket_pos)
    plug_pos = socket_pos + quat_apply(rotation, plug_offset)
    grip_offset = socket_pos.new_tensor(GRIP_OFFSET).expand_as(socket_pos)
    grip_start = plug_pos + quat_apply(rotation, grip_offset)
    outward = quat_apply(rotation, socket_pos.new_tensor(SOCKET_AXIS).expand_as(socket_pos))
    self.obj_init_pos[env_ids] = grip_start
    self.target_pos[env_ids] = grip_start + OUTWARD_TRAVEL * outward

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
    self.root_state_tensor[obj_multi_env_ids_int32,:3] = plug_pos
    self.root_state_tensor[obj_multi_env_ids_int32,3:7] = rotation
    self.root_state_tensor[obj_multi_env_ids_int32,7:13] = to_torch([0,0,0,0,0,0],device=self.device)

    plug_wall_multi_env_ids_int32 = (self.franka_actor_idx[env_ids]+2).flatten().to(dtype=torch.int32)
    self.root_state_tensor[plug_wall_multi_env_ids_int32,:3] = socket_pos
    self.root_state_tensor[plug_wall_multi_env_ids_int32,3:7] = rotation

    self.progress_buf[env_ids] = 0
    self.reset_buf[env_ids] = 0

    actor_multi_env_ids_int32 = torch.cat((obj_multi_env_ids_int32,plug_wall_multi_env_ids_int32),dim=-1).flatten().to(dtype=torch.int32)

    return self.franka_actor_idx[env_ids], actor_multi_env_ids_int32

