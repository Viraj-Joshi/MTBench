from collections import defaultdict
from typing import Dict, Tuple
import imageio
import isaacgym
import numpy as np
import os
import torch

from isaacgym import gymutil, gymtorch, gymapi
from isaacgymenvs.utils.torch_jit_utils import to_torch, tensor_clamp
from isaacgymenvs.tasks.base.vec_task import VecTask
from isaacgymenvs.tasks.franka.vec_task import task_fns
from isaacgymenvs.tasks.franka.vec_task.robot_start_poses import common_home_arm_start

from skrl.utils.isaacgym_utils import ik


@torch.jit.script
def _damped_ls_ik_pos(
    j_eef: torch.Tensor,
    u_eef_delta: torch.Tensor,
    action_scale: float,
    cur_targets: torch.Tensor,
    lower_limits: torch.Tensor,
    upper_limits: torch.Tensor,
    lmbda_eye: torch.Tensor,
) -> torch.Tensor:
    error = torch.zeros((j_eef.shape[0], 6, 1), dtype=j_eef.dtype, device=j_eef.device)
    error[:, 0:3, 0] = u_eef_delta * action_scale
    j_t = torch.transpose(j_eef, 1, 2)
    jjt = torch.bmm(j_eef, j_t) + lmbda_eye
    sol = torch.linalg.solve(jjt, error)
    dof_deltas = torch.bmm(j_t, sol).squeeze(-1)
    dof_deltas = torch.nan_to_num(dof_deltas, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.clamp(cur_targets + dof_deltas, lower_limits, upper_limits)

TASK_IDX_TO_NAME = {
    0:  "assembly",
    1:  "basketball",
    2:  "bin_picking",
    3:  "box_close",
    4:  "button_press_topdown",
    5:  "button_press_topdown_wall",
    6:  "button_press",
    7:  "button_press_wall",
    8:  "coffee_button",
    9:  "coffee_pull",
    10: "coffee_push",
    11: "dial_turn",
    12: "disassemble",
    13: "door_close",
    14: "door_lock",
    15: "door_unlock",
    16: "door_open",
    17: "drawer_close",
    18: "drawer_open",
    19: "faucet_close",
    20: "faucet_open",
    21: "hammer",
    22: "hand_insert",
    23: "handle_press_side",
    24: "handle_press",
    25: "handle_pull_side",
    26: "handle_pull",
    27: "lever_pull",
    28: "peg_insert_side",
    29: "peg_unplug_side",
    30: "pick_out_of_hole",
    31: "pick_place",
    32: "pick_place_wall",
    33: "plate_slide_back_side",
    34: "plate_slide_back",
    35: "plate_slide_side",
    36: "plate_slide",
    37: "push_back",
    38: "push",
    39: "push_wall",
    40: "reach",
    41: "reach_wall",
    42: "shelf_place",
    43: "soccer",
    44: "stick_pull",
    45: "stick_push",
    46: "sweep_into_goal",
    47: "sweep",
    48: "window_close",
    49: "window_open",
}
FRANKA_DEFAULT_DOF_STATES = [
    [-0.25, .4, 0, -2.2, -0.17, 2.6, -0.7, 0.04, 0.04], # 0
    [0,-.3, 0, -2.8, -.17, 2.6, 0.7, 0.04, 0.04],
    [.15, 0.3, 0, -2, 0, 2.45, 0.7, 0.04, 0.04],
    [0, -.4, 0, -2.9, -0.17, 2.6, -0.7, 0.04, 0.04],
    [0,-.1, 0, -2.6, -.17, 2.6, 0.7, 0.04, 0.04],
    [0,-.1, 0, -2.6, -.17, 2.6, 0.7, 0.04, 0.04],
    [0,-.2, 0, -2.9, -.17, 2.6, 0.7, 0.04, 0.04],
    [0,-.2, 0, -2.9, -.17, 2.6, 0.7, 0.04, 0.04],
    [0, -0.2, 0, -2.7, -.17, 2.6, 0.7, 0.04, 0.04],
    [0, 0.1, 0, -2.5, -.17, 2.6, 0.7, 0.04, 0.04],
    [0, 0.1, 0, -2.5, -.17, 2.6, 0.7, 0.04, 0.04], # 10
    [0, 0.6, 0, -1.7, 0, 2.4, .7, 0.04, 0.04],
    [-0.25, .3, 0, -2.4, -0.17, 2.6, -0.7, 0.04, 0.04],
    [.45, .85, 0.14485, -1.25, -0.2897, 2, -0.1, 0.04, 0.04], # door_close has a different init pos because it must not intersect with the door
    [0, 0, 0, -2.7, -.17, 2.8, 0.7, 0.04, 0.04],
    [0, 0, 0, -2.7, -.17, 2.8, 0.7, 0.04, 0.04],
    [0, 0, 0, -2.7, -.17, 2.8, 0.7, 0.04, 0.04],
    [0, -0.2, 0, -2.9, -.17, 2.8, 0.7, 0.04, 0.04],
    [0, -0.2, 0, -2.9, -.17, 2.8, 0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.8, 0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.8, 0.7, 0.04, 0.04],  # 20
    [.2, 0.1, 0, -2.6, -0.17, 2.6, -0.7, 0.04, 0.04],
    [0,.2, 0, -2.5, -.17, 2.6, 0.7, 0.04, 0.04],
    [0, -0.3, 0, -2.5, -.17, 2.6, 0, 0.04, 0.04],
    [0, 0.1, 0, -2.5, -.17, 2.6, 0.7, 0.04, 0.04],
    [0, -0.3, 0, -2.5, -.17, 2.6, 0, 0.04, 0.04],
    [0, 0.1, 0, -2.5, -.17, 2.6, 0.7, 0.04, 0.04],
    [0, -0.2, 0, -2.9, -.17, 2.8, 0.7, 0.04, 0.04],
    [0, 0.4, 0, -2.2, 0, 2.5, -0.7, 0.04, 0.04],
    [0.268, 0.489, -0.318, -1.731, 0.067, 2.136, 1.933, 0.04, 0.04],  # peg unplug, wrist aligned with the socket
    [0, 0.75, 0, -1.6, -0.17, 2.5, .8, 0.04, 0.04], # 30
    [0,.2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04],
    [0,.25, 0, -2.6, -.17, 2.8, -0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.7, 0.7, 0.04, 0.04],
    [0,.25, 0, -2.6, -.17, 2.8, -0.7, 0.04, 0.04],
    [0,.25, 0, -2.6, -.17, 2.8, -0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04], # 39
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04], # 40
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04],
    [0, -.3, 0, -2.8, -.17, 2.6, 0.7, 0.04, 0.04],
    [0, 0.6, 0, -1.45, 0, 2.06, -.87, 0.04, 0.04],
    [0, 0.6, 0, -1.45, 0, 2.06, -.87, 0.04, 0.04], # 45
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.6, -0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.8, 0.7, 0.04, 0.04],
    [0, .2, 0, -2.5, -.17, 2.8, 0.7, 0.04, 0.04],
]

# FRANKA_DEFAULT_DOF_STATES = [[0,-.2, 0, -2.9, -.17, 2.6, 0.7, 0.04, 0.04] for _ in range(len(TASK_IDX_TO_NAME))]

def transform_task_indices(task_indices: torch.tensor) -> torch.tensor:
    # if task_indices contains discontinuous integers, transform them to continuous integers
    unique_task_indices = torch.unique(task_indices)
    task_indices_map = {tid.item(): i for i, tid in enumerate(unique_task_indices)}
    return torch.tensor([task_indices_map[tid.item()] for tid in task_indices], device=task_indices.device)

class FrankaBaseEnvV2(VecTask):

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        self.cfg = cfg

        if self.cfg["env"]["seed"] > 0:
            np.random.seed(self.cfg["env"]["seed"])
            torch.manual_seed(self.cfg["env"]["seed"])

        self.max_episode_length = self.cfg["env"]["episodeLength"]

        self.action_scale = self.cfg["env"]["actionScale"]
        self.control_mode = self.cfg["env"].get("controlMode", "pd_ee_delta_pos")
        if self.control_mode not in ("pd_ee_delta_pos", "pd_joint_delta_pos"):
            raise ValueError(f"Unsupported Franka control mode {self.control_mode!r}")
        self.joint_delta_control = self.control_mode == "pd_joint_delta_pos"
        self.joint_action_scale = float(self.cfg["env"].get("jointActionScale", 0.1))
        self.robot_reset_pose = self.cfg["env"].get("robotResetPose", "common_home")
        if self.robot_reset_pose not in ("task_default", "common_home"):
            raise ValueError(f"Unsupported Franka reset pose mode {self.robot_reset_pose!r}")
        self.reset_noise = 0.0 if self.robot_reset_pose == "common_home" else self.cfg["env"].get("resetNoise", .1)
        self.aggregate_mode = self.cfg["env"]["aggregateMode"]

        # camera related variables
        self.debug_viz = self.cfg["env"]["enableDebugVis"]
        self.camera_rendering_interval = self.cfg["env"]["cameraRenderingInterval"]

        self.recorded_episodes_count = 0
        self.max_recorded_episodes = 0  # Set this to however many you want to capture

        self.camera_rendering = False
        self.camera_request_visual = False
        self.camera_frames = []

        self.ml_one_enabled = self.cfg["env"].get("metaLearningEnabled",None)
        self.meta_batch_size = self.cfg["env"].get("metaBatchSize",None)

        self.fixed = self.cfg["env"]["fixed"]
        # is the object position and target fixed per reset?
        self.up_axis = "z"
        self.up_axis_idx = 2

        self.dt = self.cfg['sim']['dt']

        self._task_embedding_offset = 53 if self.joint_delta_control else 39
        num_obs = self._task_embedding_offset
        if self.cfg["env"]["taskEmbedding"]:
            num_obs += len(set(self.cfg["env"]["tasks"]))
            
        if self.ml_one_enabled:
            self.num_envs_per_task = self.cfg["env"]["numEnvs"]//self.meta_batch_size
            assert self.cfg["env"]["numEnvs"]%self.meta_batch_size==0, "numEnvs should be divisible by metaBatchSize"
        
        # change in 3D space of the end-effector followed by a normalized torque that the gripper fingers should appl
        num_actions = 8 if self.joint_delta_control else 4

        self.cfg["env"]["numObservations"] = num_obs
        self.cfg["env"]["numActions"] = num_actions

        if "actionSpace" in self.cfg["env"]:
            action_space_type = self.cfg["env"]["actionSpace"]["type"]
            if action_space_type == "multi_discrete":
                self.actions_num = self.cfg["env"]["actionSpace"]["binsPerDim"] # number of bins per dimension
                self.action_dim = num_actions # number of actions
            elif action_space_type == "discrete":
                self.actions_num = self.cfg["env"]["actionSpace"]["numActions"] # number of choices per action dim (which is 1)
                self.action_dim = 1 # number of actions
            else: # continuous
                self.action_dim = num_actions
            
        
        # create tensor placeholders for franka
        self.task_idx = self.cfg["env"]["tasks"]  # list of tasks indexes from 0-49 (50 different possible tasks)
        self.num_tasks = len(self.task_idx)
        self.task_env_count = self.cfg["env"]["taskEnvCount"]  # list of number of envs per task

        self.init_at_random_progress = self.cfg['env']['init_at_random_progress']
        self.termination_on_success = self.cfg["env"]["termination_on_success"]
        self.reward_scale = self.cfg["env"]["reward_scale"]
        self.exempted_init_at_random_progress_tasks = self.cfg["env"]["exemptedInitAtRandomProgressTasks"]
        assert sum(self.task_env_count) == self.cfg["env"]["numEnvs"], \
            f"Sum of taskEnvCount {self.task_env_count} should be equal to num_envs {self.cfg['env']['numEnvs']}"
        assert len(self.task_idx) == len(self.task_env_count), \
            f"Length of task_idx {len(self.task_idx)} should be equal to length of task_env_count {len(self.task_env_count)}"

        super().__init__(config=self.cfg, rl_device=rl_device, sim_device=sim_device, graphics_device_id=graphics_device_id, headless=headless, virtual_screen_capture=virtual_screen_capture, force_render=force_render)

        # get gym GPU state tensors
        actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        rigid_body_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        jacobian_tensor = self.gym.acquire_jacobian_tensor(self.sim,"franka")

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_tensor)
        self.root_state_tensor = gymtorch.wrap_tensor(actor_root_state_tensor)
        self.jacobian = gymtorch.wrap_tensor(jacobian_tensor)
        # torch.Size([num_envs, num_franka_joints (15), 6 spatial degrees of freedoms (3 linear, 3 angular), num_actuated_dofs(9)])

        """
        Seven revolute joints for the arm:
        panda_joint1
        panda_joint2
        panda_joint3
        panda_joint4
        panda_joint5
        panda_joint6
        panda_joint7

        Fixed joints:
        8. panda_hand_joint
        9. panda_hand_y_axis_joint
        10. panda_hand_z_axis_joint
        11. panda_grip_vis_joint
        12. panda_leftfinger_tip_joint
        13. panda_rightfinger_tip_joint

        Prismatic joints for the gripper:
        14. panda_finger_joint1
        15. panda_finger_joint2
        """

        self._init_franka()
        self._init_data()
        self.reset_idx(torch.arange(self.num_envs, device=self.device))

    def create_sim(self):
        self.sim_params.up_axis = gymapi.UP_AXIS_Z
        self.sim_params.gravity.x = 0
        self.sim_params.gravity.y = 0
        self.sim_params.gravity.z = -9.81
        self.sim = super().create_sim(
            self.device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self._create_ground_plane()
        self._create_envs(self.num_envs, self.cfg["env"]['envSpacing'], int(np.sqrt(self.num_envs)))

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

    def _refresh_sim_tensors(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)

    def _compute_universal_obs_gpu(self):
        panda_leftfinger_tip_rigid_body_states = self.rigid_body_states[self._panda_lfinger_rb_idx].view(-1, 13)
        panda_rightfinger_tip_rigid_body_states = self.rigid_body_states[self._panda_rfinger_rb_idx].view(-1, 13)
        panda_eef_rigid_body_states = self.rigid_body_states[self._panda_eef_rb_idx].view(-1, 13)

        eef_pos = panda_eef_rigid_body_states[:, 0:3]

        self.franka_lfinger_pos.copy_(panda_leftfinger_tip_rigid_body_states[:, 0:3])
        self.franka_rfinger_pos.copy_(panda_rightfinger_tip_rigid_body_states[:, 0:3])

        gripper_distance_apart = torch.norm(
            self.franka_rfinger_pos - self.franka_lfinger_pos, dim=-1
        )
        normalized_openess = torch.clip(
            gripper_distance_apart / 0.095, 0.0, 1.0
        ).unsqueeze(-1)

        # Shift previous [0:18] into [18:36] via non-overlapping scratch buffer
        self._prev_obs_18_buf.copy_(self.obs_buf[:, 0:18])
        self.obs_buf[:, 18:36].copy_(self._prev_obs_18_buf)
        self.obs_buf[:, 0:3].copy_(eef_pos)
        self.obs_buf[:, 3:4].copy_(normalized_openess)

    def _maybe_init_tcp(self):
        """Record the initial tool-center-point once (kept outside the compiled region to avoid a recompile)."""
        if self.tcp_init is None:
            lfinger = self.rigid_body_states[self._panda_lfinger_rb_idx, 0:3]
            rfinger = self.rigid_body_states[self._panda_rfinger_rb_idx, 0:3]
            self.tcp_init = (lfinger + rfinger) / 2

    def _finalize_obs_buf(self):
        if self.ml_one_enabled:
            self.obs_buf[:, 36:39].zero_()
        else:
            self.obs_buf[:, 36:39].copy_(self.target_pos)
        if self.joint_delta_control:
            arm_ids = self._franka_arm_dof_idx_long
            position = self.dof_state[arm_ids, 0].view(self.num_envs, 7)
            target = self.dof_targets_all[arm_ids, 0].view(self.num_envs, 7)
            self.obs_buf[:, 39:46].copy_(position)
            self.obs_buf[:, 46:53].copy_(target - position)
        if self._task_embedding_enabled:
            self.obs_buf[:, self._task_embedding_offset:].copy_(self.task_embedding)

    def _finalize_reward_buf(self):
        if not self.termination_on_success:
            self.reset_buf.copy_((self.progress_buf >= self.max_episode_length - 1).to(self.reset_buf.dtype))

        if self.reward_scale != 1.0:
            self.rew_buf.mul_(
                torch.where(self.success_buf, self._ones_rew_scale, self._default_rew_scale)
            )

    def _task_obs(self, g):
        obj_state = g["obs_fn"](self, g["env_ids"])
        self.obs_buf[g["start"]:g["end"], 4:18].copy_(obj_state)
        return obj_state

    def _task_reward(self, g, obj_state):
        start, end = g["start"], g["end"]
        rew, rst, suc = g["reward_fn"](
            self.reset_buf[start:end],
            self.progress_buf[start:end],
            self.actions[start:end],
            self._reward_franka_dof_pos[start:end],
            self.franka_lfinger_pos[start:end],
            self.franka_rfinger_pos[start:end],
            self.max_episode_length,
            self.tcp_init[start:end],
            self.target_pos[start:end],
            obj_state,
            self.obj_init_pos[start:end],
            self.last_rand_vecs[start:end],
            self.rigid_body_states,
            self.dof_state,
            self._franka_rb_start_idx_long[start:end],
            self._franka_dof_start_idx_long[start:end],
        )
        self.reset_buf[start:end].copy_(rst)
        self.success_buf[start:end].copy_(suc)
        self.rew_buf[start:end].copy_(suc.float() if self._sparse_reward else rew)

    def _update_reward_dof_pos(self):
        self._reward_franka_dof_pos.copy_(
            self.dof_state[self.franka_dof_idx, 0].view(self.num_envs, self.num_franka_dofs)
        )

    def _obs_and_reward_body(self):
        """Obs + reward for every task group. Pure GPU work, traced by `torch.compile` when enabled."""
        self._compute_universal_obs_gpu()
        self._update_reward_dof_pos()
        for g in self._task_groups:
            self._task_reward(g, self._task_obs(g))
        self._finalize_obs_buf()
        self._finalize_reward_buf()

    def compute_observations_and_reward(self):
        """Per-step hot path: refresh sim tensors, then run the (compiled) fused obs + reward body."""
        self._refresh_sim_tensors()
        self._maybe_init_tcp()
        self._obs_and_reward_fn()

    def compute_observations(self):
        """Observation-only refresh (e.g. after an external `reset_idx`). Eager; not on the per-step path."""
        self._refresh_sim_tensors()
        self._maybe_init_tcp()
        self._compute_universal_obs_gpu()
        for g in self._task_groups:
            self._task_obs(g)
        self._finalize_obs_buf()

    def compute_reward(self, actions):
        """Reward-only pass over the current obs buffer. Eager; not on the per-step path."""
        self._update_reward_dof_pos()
        for g in self._task_groups:
            self._task_reward(g, self.obs_buf[g["start"]:g["end"], 4:18])
        self._finalize_reward_buf()

    def pre_physics_step(self, actions):
        # Copy in-place into persistent `self.actions` (avoids a per-step allocation)
        self.actions.copy_(actions)

        u_gripper = self.actions[:, -1] * 100.0
        lower = self.franka_dof_lower_limits[:7]
        upper = self.franka_dof_upper_limits[:7]
        arm_ids = self._franka_arm_dof_idx_long
        if self.joint_delta_control:
            position = self.dof_state[arm_ids, 0].view(self.num_envs, 7)
            targets = torch.clamp(
                position + self.actions[:, :7] * self.joint_action_scale, lower, upper
            )
        else:
            current_targets = self.dof_targets_all[arm_ids, 0].view(self.num_envs, 7)
            targets = _damped_ls_ik_pos(
                self.jacobian[:, 7, :, :7],
                self.actions[:, :3],
                self.action_scale,
                current_targets,
                lower,
                upper,
                self._ik_lmbda_eye,
            )

        self.dof_targets_all.view(-1).index_copy_(0, self._franka_arm_dof_idx_long, targets.reshape(-1))

        self._gripper_control[:, 0] = torch.clamp(
            u_gripper, -self._gripper_effort_limit_0, self._gripper_effort_limit_0
        )
        self._gripper_control[:, 1] = torch.clamp(
            u_gripper, -self._gripper_effort_limit_1, self._gripper_effort_limit_1
        )
        self.effort_control_all.view(-1).index_copy_(
            0, self._franka_gripper_dof_idx_long, self._gripper_control.reshape(-1)
        )

        # Deploy actions
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_targets_all),
            gymtorch.unwrap_tensor(self.franka_actor_idx),
            len(self.franka_actor_idx),
        )
        self.gym.set_dof_actuation_force_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.effort_control_all),
            gymtorch.unwrap_tensor(self.franka_actor_idx),
            len(self.franka_actor_idx),
        )

    def render_headless(self):
        if self.control_steps % 5 == 0:
            imageio.imwrite(f'debug/scene_{self.control_steps}.png', self.torch_camera_tensor.cpu().numpy())
            self.camera_frames.append(self.torch_camera_tensor.clone())

    def post_physics_step(self):
        self.progress_buf += 1

        env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() > 0:
            self.reset_idx(env_ids)

        self.compute_observations_and_reward()

        self._process_camera_logic()

        self.cumulatives["reward"] += self.rew_buf
        self.cumulatives["success"] += self.success_buf
        env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)

        # reward, success, and episode length logging (vectorized: 2 syncs instead of ~102)
        if env_ids.numel() > 0:
            self.extras['episode'] = {}
            cum_rew = self.cumulatives["reward"]
            cum_suc = self.cumulatives["success"]
            suc_bool = cum_suc > 0

            # Partition sorted `env_ids` across contiguous task groups with a single small D2H copy
            cuts = torch.searchsorted(env_ids, self._group_bounds_gpu).tolist()

            self.extras['episode']['success'] = suc_bool.clone()
            self.extras['episode']["success_count_per_episode"] = cum_suc[env_ids].clone()

            # Group slices by `tid` (handles both unique-task MT10/MT50 and duplicate-tid configs)
            tid_to_ids = {}
            for g_idx, g in enumerate(self._task_groups):
                c0, c1 = cuts[g_idx], cuts[g_idx + 1]
                tid = g["tid"]
                sub = env_ids[c0:c1]
                if tid not in tid_to_ids:
                    tid_to_ids[tid] = sub
                elif sub.numel() > 0:
                    tid_to_ids[tid] = torch.cat((tid_to_ids[tid], sub), dim=0)

            # Batch scalar means on GPU and transfer to CPU in a single `.tolist()` sync
            mean_tensors = [suc_bool[env_ids].float().mean()]
            active_tids = []
            for tid, env_ids_counted in tid_to_ids.items():
                if env_ids_counted.numel() > 0:
                    mean_tensors.append(suc_bool[env_ids_counted].float().mean())
                    active_tids.append(tid)
                self.extras['episode'][f"task_{tid}_reward"] = cum_rew[env_ids_counted].clone()
                self.extras['episode'][f"task_{tid}_success"] = suc_bool[env_ids_counted].clone()
                self.extras['episode'][f"task_{tid}_eplength"] = self.progress_buf[env_ids_counted].clone()
                self.extras['episode'][f"task_{tid}_success_count_per_episode"] = cum_suc[env_ids_counted].clone()

            scalar_vals = torch.stack(mean_tensors).tolist()
            self.extras['episode']["average_environment_success_rate"] = scalar_vals[0]
            if active_tids:
                task_success_rates = scalar_vals[1:]
                self.extras['episode']["average_task_success_rate"] = sum(task_success_rates) / len(task_success_rates)

            cum_rew[env_ids] = 0
            cum_suc[env_ids] = 0
        else:
            self.extras.pop('episode', None)

    def _process_camera_logic(self):
        """
        Consolidated logic for scheduling, capturing, and saving camera frames to extras.
        Replaces render_headless and get_debug_viz.
        """
        # Default to None every step
        self.extras["debug_visual"] = None

        if not self.debug_viz:
            return

        if not self._debug_dir_ready:
            os.makedirs('/var/local/viraj/MTBench/debug/', exist_ok=True)
            self._debug_dir_ready = True

        # --- SCHEDULING LOGIC ---
        # If we haven't reached our limit, REQUEST recording for the next episode
        if self.recorded_episodes_count < self.max_recorded_episodes:
            self.camera_request_visual = True
        # Optional: If you ALSO want periodic recording later (e.g. check in every 10k steps)
        elif self.control_steps % self.camera_rendering_interval == 0:
            self.camera_request_visual = True
        
        # --- START RECORDING ---
        # If requested, start recording when the episode resets (progress == 1)
        if self.camera_request_visual and self.progress_buf[-1] == 1:
            self.camera_rendering = True
            self.camera_frames = [] 

        # --- CAPTURE FRAMES ---
        if self.camera_rendering:
            # Subsample: capture every 5th frame
            if self.progress_buf[-1] % 5 == 0:
                self.camera_frames.append(self.torch_camera_tensor.clone())

            # --- FINISH & SAVE ---
            expected_frames = self.max_episode_length / 5
            if len(self.camera_frames) >= expected_frames:
                self.camera_rendering = False
                self.camera_request_visual = False # Reset request
                self.recorded_episodes_count += 1  # Increment counter
                
                # Stack frames: (Time, Height, Width, Channels) -> (1, T, C, H, W)
                camera_stack = torch.stack(self.camera_frames, dim=0)
                camera_stack = camera_stack.permute(0, 3, 1, 2).unsqueeze(0)
                
                self.extras["debug_visual"] = camera_stack
    
    @property
    def task_idx2name(self):
        return TASK_IDX_TO_NAME
    
    def _init_franka(self):
        """Initialize values for the franka. For examples, 
        the default DoF position, velocity, and target tensors.
        """
        reset_states = FRANKA_DEFAULT_DOF_STATES
        if self.robot_reset_pose == "common_home":
            reset_states = [
                (*common_home_arm_start(TASK_IDX_TO_NAME[task_id], state[:7]), *state[7:])
                for task_id, state in enumerate(reset_states)
            ]
        self.franka_default_dof_pos = [to_torch(state, device=self.device) for state in reset_states]
        self.franka_dof_idx = torch.stack([self.franka_dof_start_idx + i for i in range(self.num_franka_dofs)], dim=1).flatten()
        self.franka_dof_states = self.dof_state[self.franka_dof_idx, :].view(self.num_envs, -1, 2) # creates a copy!
        self.franka_dof_pos = self.franka_dof_states[..., 0]
        self.franka_dof_vel = self.franka_dof_states[..., 1]
        
        franka_rigid_body_idx = torch.stack([self.franka_rigid_body_start_idx + i for i in range(self.num_franka_rigid_bodies)], dim=1).flatten()
        self.franka_rigid_body_states = self.rigid_body_states[franka_rigid_body_idx, :].view(self.num_envs, -1, 13) # creates a copy!
                
        self.dof_targets_all = torch.zeros((self.gym.get_sim_dof_count(self.sim), 1), device=self.device).to(dtype=torch.float)
        self.franka_dof_targets = self.dof_targets_all[self.franka_dof_idx].view(self.num_envs, -1) # creates a copy!

        self.effort_control_all = torch.zeros((self.gym.get_sim_dof_count(self.sim), 1), dtype=torch.float, device=self.device)
        self._effort_control = self.effort_control_all[self.franka_dof_idx].view(self.num_envs, -1) # creates a copy!
        self._gripper_control = self._effort_control[:, 7:9]

        
        self.task_indices = []
        for i, count in zip(self.task_idx, self.task_env_count):
            self.task_indices.extend([i]*count)
        self.task_indices = torch.tensor(self.task_indices, device=self.device)

        if self.cfg["env"]["taskEmbedding"]:
            # Transform task indices to get continuous indices
            transformed_indices = transform_task_indices(self.task_indices)
            num_unique_tasks = len(torch.unique(transformed_indices))
            
            # Use the transformed indices for one-hot encoding
            self.task_embedding = torch.nn.functional.one_hot(
                transformed_indices, 
                num_unique_tasks
            ).float()
        self.success_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool)
        self.extras["episode_cumulative"] = {}
        # transform task indices to be consecutive integers to reduce task embedding dim 
        self.extras["task_indices"] = transform_task_indices(self.task_indices)
        # record task names
        ordered_task_names = [self.task_idx2name[tid.item()] for tid in torch.unique(self.task_indices)]
        self.extras["ordered_task_names"] = list(map(lambda s: s.replace("_", "-"), ordered_task_names))


        self.cumulatives = defaultdict(lambda: torch.zeros(self.num_envs, device=self.device))

        if self.debug_viz:
            self.camera_frames = []

        self.camera_rendering = False  # by default, don't render camera except for viewer camera, which is controlled by headless flag
        self.camera_request_visual = False
        self._debug_dir_ready = False

        # Precompute static index tensors, scalar limits, and scratch buffers to avoid per-step allocations/syncs
        franka_dof_idx_2d = self.franka_dof_idx.view(self.num_envs, self.num_franka_dofs).to(dtype=torch.long)
        self._franka_arm_dof_idx_long = franka_dof_idx_2d[:, :-2].reshape(-1).contiguous()
        self._franka_gripper_dof_idx_long = franka_dof_idx_2d[:, -2:].reshape(-1).contiguous()
        self._franka_rb_start_idx_long = self.franka_rigid_body_start_idx.to(dtype=torch.long).contiguous()
        self._franka_dof_start_idx_long = self.franka_dof_start_idx.to(dtype=torch.long).contiguous()
        self._panda_lfinger_rb_idx = self._franka_rb_start_idx_long + 10
        self._panda_rfinger_rb_idx = self._franka_rb_start_idx_long + 12
        self._panda_eef_rb_idx = self._franka_rb_start_idx_long + 13
        self._gripper_effort_limit_0 = float(self._franka_effort_limits[-2].item())
        self._gripper_effort_limit_1 = float(self._franka_effort_limits[-1].item())
        self._ik_lmbda_eye = torch.eye(6, device=self.device, dtype=torch.float) * (0.05 ** 2)
        self._prev_obs_18_buf = torch.zeros((self.num_envs, 18), device=self.device, dtype=torch.float)
        self._reward_franka_dof_pos = torch.zeros(
            (self.num_envs, self.num_franka_dofs), device=self.device, dtype=torch.float
        )
        self._ones_rew_scale = torch.ones(self.num_envs, device=self.device, dtype=torch.float)
        self._default_rew_scale = torch.full(
            (self.num_envs,), float(self.reward_scale), device=self.device, dtype=torch.float
        )
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float)
        self.franka_lfinger_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float)
        self.franka_rfinger_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float)
        self.obj_pos = self.obs_buf[:, 4:7]

        # Precompute contiguous task-group slices
        self._task_groups = []
        bounds = [0]
        offset = 0
        for tid, env_count in zip(self.task_idx, self.task_env_count):
            task_name = self.task_idx2name[tid]
            mod = getattr(task_fns, task_name)
            start = offset
            end = offset + env_count
            self._task_groups.append({
                "tid": tid,
                "task_name": task_name,
                "start": start,
                "end": end,
                "env_ids": torch.arange(start, end, device=self.device, dtype=torch.long),
                "obs_fn": mod.compute_observations,
                "reward_fn": mod.compute_reward,
                "reset_fn": mod.reset_env,
            })
            offset = end
            bounds.append(offset)
        self._group_bounds_gpu = torch.tensor(bounds, device=self.device, dtype=torch.long)
        self._sparse_reward = bool(self.cfg["env"]["sparse_reward"])
        self._task_embedding_enabled = bool(self.cfg["env"]["taskEmbedding"])

        # Fuse all 50 per-task obs + reward bodies into a few Triton kernels (compiled lazily on first step)
        self.use_torch_compile = bool(self.cfg["env"].get("useTorchCompile", True)) and str(self.device).startswith("cuda")
        if self.use_torch_compile:
            self._obs_and_reward_fn = torch.compile(self._obs_and_reward_body)
        else:
            self._obs_and_reward_fn = self._obs_and_reward_body
        
    def _create_envs(self, num_envs, spacing, num_per_row):
        #------------------- prepare Franka and table assets shared by all envs -------------------#
        default_asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../assets")
        asset_root = default_asset_root
        franka_asset_file = "urdf/franka_description/robots/franka_panda_gripper.urdf"
        
        if "asset" in self.cfg["env"]:
            asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.cfg["env"]["asset"].get("assetRoot", asset_root))
            franka_asset_file = self.cfg["env"]["asset"].get("assetFileNameFranka", franka_asset_file)
        
        # load franka asset
        franka_asset_options = gymapi.AssetOptions()
        franka_asset_options.flip_visual_attachments = True
        franka_asset_options.fix_base_link = True
        franka_asset_options.collapse_fixed_joints = False
        franka_asset_options.disable_gravity = True
        franka_asset_options.thickness = 0.001
        franka_asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        franka_asset_options.use_mesh_materials = True
        franka_asset = self.gym.load_asset(self.sim, asset_root, franka_asset_file, franka_asset_options)
        
        # Create table asset
        table_pos = [0.0, 0.0, 1.0]
        table_thickness = 0.054
        table_opts = gymapi.AssetOptions()
        table_opts.fix_base_link = True
        # The table asset uses one slab collider and four visual-only borders.
        table_opts.use_mesh_materials = True
        table_asset = self.gym.load_asset(self.sim, default_asset_root, "urdf/metaworld_table.urdf", table_opts)
        
        # Create table stand asset
        table_stand_height = 0.01
        table_stand_pos = [-0.6, 0.0, 1.0 + table_thickness / 2 + table_stand_height / 2]
        table_stand_opts = gymapi.AssetOptions()
        table_stand_opts.fix_base_link = True
        table_stand_asset = self.gym.create_box(self.sim, *[0.2, 0.2, table_stand_height], table_opts)
        
        franka_dof_stiffness = to_torch([1600, 1600, 1600, 1600, 1600, 1600, 1600, 1.0e6, 1.0e6], dtype=torch.float, device=self.device)
        franka_dof_damping = to_torch([80, 80, 80, 80, 80, 80, 80, 1.0e2, 1.0e2], dtype=torch.float, device=self.device)

        # set franka dof properties
        franka_dof_props = self.gym.get_asset_dof_properties(franka_asset)
        self.num_franka_dofs = self.gym.get_asset_dof_count(franka_asset)
        self.num_franka_rigid_bodies = self.gym.get_asset_rigid_body_count(franka_asset)
        self.franka_dof_lower_limits = []
        self.franka_dof_upper_limits = []
        self._franka_effort_limits = []
        for i in range(self.num_franka_dofs):
            franka_dof_props['driveMode'][i] = gymapi.DOF_MODE_POS if i <= 6 else gymapi.DOF_MODE_EFFORT
            if self.physics_engine == gymapi.SIM_PHYSX:
                franka_dof_props['stiffness'][i] = franka_dof_stiffness[i]
                franka_dof_props['damping'][i] = franka_dof_damping[i]
            else:
                if i <= 6:
                    franka_dof_props['stiffness'][i] = franka_dof_stiffness[i]
                    franka_dof_props['damping'][i] = franka_dof_damping[i]
                else:
                    franka_dof_props['stiffness'][i] = 0
                    franka_dof_props['damping'][i] = 0

            self.franka_dof_lower_limits.append(franka_dof_props['lower'][i])
            self.franka_dof_upper_limits.append(franka_dof_props['upper'][i])
            self._franka_effort_limits.append(franka_dof_props['effort'][i])

        self.franka_dof_lower_limits = to_torch(self.franka_dof_lower_limits, device=self.device)
        self.franka_dof_upper_limits = to_torch(self.franka_dof_upper_limits, device=self.device)
        self._franka_effort_limits = to_torch(self._franka_effort_limits, device=self.device)
        self._franka_effort_limits[[7,8]] = 50
        self.franka_dof_speed_scales = torch.ones_like(self.franka_dof_lower_limits)
        self.franka_dof_speed_scales[[7, 8]] = 0.1
        # franka_dof_props['effort'][7] = 100
        # franka_dof_props['effort'][8] = 100
        
        # define start pose for franka
        franka_start_pose = gymapi.Transform()
        franka_start_pose.p = gymapi.Vec3(-0.55, 0.0, 1.0 + table_thickness / 2 + table_stand_height)
        franka_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        # Define start pose for table
        table_start_pose = gymapi.Transform()
        table_start_pose.p = gymapi.Vec3(*table_pos)
        table_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
        self._table_surface_pos = np.array(table_pos) + np.array([0, 0, table_thickness / 2])

        # Define start pose for table stand
        table_stand_start_pose = gymapi.Transform()
        table_stand_start_pose.p = gymapi.Vec3(*table_stand_pos)
        table_stand_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
        
        self.num_table_rigid_bodies = self.gym.get_asset_rigid_body_count(table_asset) \
            + self.gym.get_asset_rigid_body_count(table_stand_asset)
        #-------------------------------------------------------------------------------------#
        
        self.frankas = []
        self.envs = []
        self.objects = []
        self.random_reset_space_task = [None]*len(FRANKA_DEFAULT_DOF_STATES)
        self.franka_actor_idx = torch.zeros(self.num_envs, device=self.device).to(dtype=torch.int32)
        # where the first franka dof starts in each env 
        self.franka_dof_start_idx = torch.zeros(self.num_envs, device=self.device).to(dtype=torch.int32)
        # where the first franka rigid body starts in each env 
        self.franka_rigid_body_start_idx = torch.zeros(self.num_envs, device=self.device).to(dtype=torch.int32)
        i = 0  # count the current env idx
        
        total_actor_count = 0
        total_dof_count = 0
        total_rigid_body_count = 0
        for tid, env_count in zip(self.task_idx, self.task_env_count):
            task_name = self.task_idx2name[tid]
            print("Creating %d Franka environments for task %s" % (env_count, task_name))
            # create envs
            env_fn = getattr(task_fns, task_name).create_envs
            envs, franks, objects, random_reset_space, num_task_actors, num_task_dof, num_task_rigid_bodies = env_fn(
                self, env_count, spacing, num_per_row,
                franka_asset, franka_start_pose, franka_dof_props,
                table_asset, table_start_pose, table_stand_asset, table_stand_start_pose,    
            )
            self.envs.extend(envs)
            self.frankas.extend(franks)
            self.objects.extend(objects)
            self.random_reset_space_task[tid] = random_reset_space
            for _ in range(env_count):
                self.franka_actor_idx[i] = total_actor_count
                total_actor_count += num_task_actors + 3
                
                self.franka_dof_start_idx[i] = total_dof_count
                total_dof_count += num_task_dof + self.num_franka_dofs
                
                self.franka_rigid_body_start_idx[i] = total_rigid_body_count
                total_rigid_body_count += \
                    num_task_rigid_bodies + self.num_franka_rigid_bodies + self.num_table_rigid_bodies
                
                i += 1
            
        env_ptr = self.envs[0]
        franka_actor = self.frankas[0]
        self.eef_handle = self.gym.find_actor_rigid_body_handle(env_ptr, franka_actor, "panda_grip_site")
        self.lfinger_handle = self.gym.find_actor_rigid_body_handle(env_ptr, franka_actor, "panda_leftfinger_tip")
        self.rfinger_handle = self.gym.find_actor_rigid_body_handle(env_ptr, franka_actor, "panda_rightfinger_tip")
        
        # add camera
        # TODO: need to add camera to each env for visual based tasks

        if self.debug_viz:
            self.camera_props = gymapi.CameraProperties()
            self.camera_props.width = self.cfg["env"]["cameraWidth"]
            self.camera_props.height = self.cfg["env"]["cameraHeight"]
            self.camera_props.enable_tensors = True
            
            # Attach camera to the last environment
            self.rendering_camera = self.gym.create_camera_sensor(self.envs[0], self.camera_props)
            if self.rendering_camera != -1:
                self.gym.set_camera_location(self.rendering_camera, self.envs[0], gymapi.Vec3(-.5, -1, 1.5), gymapi.Vec3(0, 0, 1))
                video_frame_tensor = self.gym.get_camera_image_gpu_tensor(self.sim, self.envs[0], self.rendering_camera, gymapi.IMAGE_COLOR)
                self.torch_camera_tensor = gymtorch.wrap_tensor(video_frame_tensor).view((self.camera_props.height, self.camera_props.width, 4))

            img_dir = "debug"
            if not os.path.exists(img_dir):
                os.mkdir(img_dir)
    
    def _init_data(self):
        self.tcp_init = None
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_init_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.env_id_to_task_id = [-1 for _ in range(self.num_envs)]

        self.last_rand_vecs = torch.zeros((self.num_envs, 6), device=self.device)
        self.last_rand_vecs_test = torch.zeros((self.num_envs, 6), device=self.device)

        total_count = 0
        for tid, env_count in zip(self.task_idx, self.task_env_count):
            self.env_id_to_task_id[total_count:total_count+env_count] = [tid for _ in range(env_count)]
            # exempted_init_at_random_progress_tasks is a list of task ids that should not be initialized at random progress
            if not self.init_at_random_progress or tid in self.exempted_init_at_random_progress_tasks:
                self.progress_buf[total_count:total_count+env_count] = 0
            else:
                self.progress_buf[total_count:total_count+env_count] = torch.randint_like(self.progress_buf[total_count:total_count+env_count], high=int(self.max_episode_length))
                
            total_count += env_count

    def reset_idx(self, env_ids):
        if env_ids.numel() == 0:
            return

        # Ensure ascending order so `searchsorted` partitions `env_ids` into contiguous task slices in 1 D2H copy
        env_ids_sorted, _ = torch.sort(env_ids.to(dtype=torch.long))
        cuts = torch.searchsorted(env_ids_sorted, self._group_bounds_gpu).tolist()

        active_resets = []
        for g_idx, g in enumerate(self._task_groups):
            c0, c1 = cuts[g_idx], cuts[g_idx + 1]
            if c1 > c0:
                active_resets.append((g, env_ids_sorted[c0:c1]))

        dof_multi_env_ids_int32 = []
        actor_multi_env_ids_int32 = []

        for g, ids in active_resets:
            reset_dof_actor_indices, reset_root_actor_indices = g["reset_fn"](
                self, g["tid"], ids, self.random_reset_space_task[g["tid"]]
            )
            dof_multi_env_ids_int32.append(reset_dof_actor_indices)
            actor_multi_env_ids_int32.append(reset_root_actor_indices)

        dof_multi_env_ids_int32 = torch.hstack(dof_multi_env_ids_int32).flatten().to(dtype=torch.int32)
        actor_multi_env_ids_int32 = torch.hstack(actor_multi_env_ids_int32).flatten().to(dtype=torch.int32)
        franka_env_ids_int32 = self.franka_actor_idx[env_ids_sorted].to(dtype=torch.int32)

        self.gym.set_dof_position_target_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_targets_all),
            gymtorch.unwrap_tensor(franka_env_ids_int32),
            len(franka_env_ids_int32),
        )
        self.gym.set_dof_actuation_force_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.effort_control_all),
            gymtorch.unwrap_tensor(franka_env_ids_int32),
            len(franka_env_ids_int32),
        )
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_state_tensor),
            gymtorch.unwrap_tensor(actor_multi_env_ids_int32),
            len(actor_multi_env_ids_int32),
        )
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(dof_multi_env_ids_int32),
            len(dof_multi_env_ids_int32),
        )

        self.success_buf[env_ids_sorted] = 0
        self.extras.pop('episode', None)

    def set_meta_parameters(self,train, num_total_tasks):
        """ Randomly sample meta_batch_size tasks from the set of all 50 tasks for either training or testing,
            and set the last_rand_vecs to the sampled training/testing tasks.
        MUST call reset after this function is called to reset the envs to the new tasks.

        Returns the sampled tasks as indexes
        """
        assert self.meta_batch_size <= num_total_tasks, "meta_batch_size should be less than or equal to num_total_tasks"

        task_indices = np.random.permutation(num_total_tasks)[:self.meta_batch_size] # permute [0,...,49]
        # task_indices = np.arange(num_total_tasks)[:self.meta_batch_size]
        if train:
            for i, task_idx in enumerate(task_indices):
                self.last_rand_vecs[i*self.num_envs_per_task:(i+1)*self.num_envs_per_task] = self.all_train_tasks[task_idx]
            return task_indices
        else:
            self.last_rand_vecs[:] = self.all_train_tasks[task_indices[0]]
            return [task_indices[0]]

    ##########################################################################################