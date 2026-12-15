"""Joint reset poses for the Farama-aligned 3-pose Franka split (preserving per-task wrist orientation)."""

# Seven arm joints in radians. The fingers keep their existing reset angles.
CENTER_ARM_START = (-0.006594, 0.159436, 0.006678, -2.194352, -0.001506, 2.353792, -0.784330)  # TCP (0.00, 0.00, 0.22) m relative to the table.
NEAR_ARM_START = (0.013003, -0.415266, -0.014478, -2.842006, -0.008921, 2.426706, -0.778901)  # TCP (-0.20, 0.00, 0.22) m relative to the table.
# door_close keeps its original default_arm_start ((9.1, 36.2, 15.5) cm) because Farama's
# (0, 50, 15) cm starts outside the table border wall and behind the door tip.

NEAR_TASKS = {
    "button_press",
    "button_press_topdown",
    "button_press_topdown_wall",
    "button_press_wall",
    "coffee_button",
    "coffee_pull",
    "coffee_push",
    "disassemble",
    "door_lock",
    "door_open",
    "door_unlock",
    "drawer_close",
    "drawer_open",
    "faucet_close",
    "faucet_open",
    "hammer",
    "handle_press",
    "handle_press_side",
    "handle_pull",
    "handle_pull_side",
    "lever_pull",
    "shelf_place",
    "window_close",
    "window_open",
}

# Per-task panda_joint7 (wrist roll) solved to preserve each task's original world-frame wrist
# orientation while keeping arm joints 1..6 fixed at the task's shared pose.
TASK_WRIST_Q7 = {
    "assembly": -0.594703,
    "basketball": 0.559671,
    "bin_picking": 0.551062,
    "box_close": -0.840329,
    "button_press_topdown": 0.565105,
    "button_press_topdown_wall": 0.565105,
    "button_press": 0.556358,
    "button_press_wall": 0.556358,
    "coffee_button": 0.565105,
    "coffee_pull": 0.560731,
    "coffee_push": 0.560731,
    "dial_turn": 0.701062,
    "disassemble": -0.593643,
    "door_close": -0.016637,
    "door_lock": 0.549112,
    "door_unlock": 0.549112,
    "door_open": 0.549112,
    "drawer_close": 0.549112,
    "drawer_open": 0.549112,
    "faucet_close": 0.549112,
    "faucet_open": 0.549112,
    "hammer": -1.043641,
    "hand_insert": 0.550925,
    "handle_press_side": -0.121544,
    "handle_press": 0.560731,
    "handle_pull_side": -0.121544,
    "handle_pull": 0.560731,
    "lever_pull": 0.549112,
    "peg_insert_side": -0.698938,
    "pick_out_of_hole": 0.672380,
    "pick_place": -0.849075,
    "pick_place_wall": -0.849075,
    "plate_slide_back_side": -0.860577,
    "plate_slide_back": 0.547301,
    "plate_slide_side": -0.860577,
    "plate_slide": -0.860577,
    "push_back": -0.849075,
    "push": -0.849075,
    "push_wall": -0.849075,
    "reach": -0.849075,
    "reach_wall": -0.849075,
    "shelf_place": -0.843642,
    "soccer": 0.559671,
    "stick_pull": -0.868938,
    "stick_push": -0.868938,
    "sweep_into_goal": -0.849075,
    "sweep": -0.849075,
    "window_close": 0.549112,
    "window_open": 0.549112,
}


def common_home_arm_start(task_name, default_arm_start):
    if task_name in ("peg_unplug_side", "door_close"):
        # Keep peg_unplug_side aligned with the socket and door_close inside the table
        # behind the open door panel.
        return tuple(default_arm_start)
    if task_name in NEAR_TASKS:
        base = NEAR_ARM_START
    else:
        base = CENTER_ARM_START
    q7 = TASK_WRIST_Q7.get(task_name, base[6])
    return (*base[:6], q7)
