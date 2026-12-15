# MTBench (Franka) vs. Farama Meta-World v3 — Plain-English Differences

What actually differs from Farama Meta-World v3 (`f64d245e75fd`) if you are reading these tasks fresh. Minor ±1 mm Z jitter and visual-only mesh differences are omitted.

## Shared Differences Across All Tasks
- **Robot:** Uses a Franka Panda (`0.855 m` reach, thicker gripper, joint-delta control) instead of a Sawyer (`1.26 m` reach). Several objects/fixtures sit slightly closer to the robot so they stay within Franka's reach.
- **Robot start poses (`robotResetPose=common_home`):** 48 of 50 tasks share just 2 arm homes — **Center** (24 open-table/bin/wall/stick tasks) and **Near** (24 front-fixture tasks) — raised slightly higher than Sawyer so Franka's thicker fingers clear tabletop objects, while keeping each task's original wrist roll. **Door Close** (starts inside the table behind the open door) and **Peg Unplug Side** (starts aligned with the side socket) keep their task-specific starts.
- **Table rails:** Same `80 × 140 cm` tabletop, but the 4 perimeter rails are visual-only here instead of physical colliders.
- **Reset sampling:** Episodes resample uniformly on every reset (`fixed=False`) instead of cycling through 50 frozen vectors. Only `coffee_pull`, `coffee_push`, `pick_place`, and `pick_place_wall` enforce Farama's minimum start-to-goal separation; the other multi-object tasks sample object and goal boxes independently.

## Per-Task Differences (Asset & Randomization)

| ID | Task | Asset Differences | Object / Goal Randomization Differences |
|---:|---|---|---|
| 00 | `assembly` | Same | Nut and peg both start slightly closer to the robot; no minimum nut-to-peg separation check. |
| 01 | `basketball` | Hoop rim is ~28% wider for PhysX stability; ball is slightly heavier (`113 g` vs `100 g`). | Same. |
| 02 | `bin_picking` | Same | Cube only varies front-to-back along a single line in the source bin (instead of across the full bin width) and spawns slightly higher. |
| 03 | `box_close` | Lid uses box colliders instead of mesh colliders. | Lid starts slightly closer to the robot and the box base slightly farther away; no minimum lid-to-base separation check. |
| 04 | `button_press_topdown` | Button uses capsule colliders instead of cylinders. | Button housing sits slightly closer to the robot. |
| 05 | `button_press_topdown_wall` | Button uses capsule colliders instead of cylinders. | Housing sits slightly closer to the robot; the wall moves together with the housing instead of staying fixed on the table. |
| 06 | `button_press` | Button uses capsule colliders instead of cylinders. | Button housing spans a wider front-to-back range extending slightly closer to the robot. |
| 07 | `button_press_wall` | Button uses capsule colliders instead of cylinders. | Housing sits slightly closer to the robot; the wall moves together with the housing instead of staying fixed on the table. |
| 08 | `coffee_button` | Coffee spout is a box instead of a cylinder. | Machine range matches, but the mug starts closer to the coffee machine. |
| 09 | `coffee_pull` | Coffee spout is a box instead of a cylinder. | Mug, goal, and separation match; the coffee machine sits farther back behind the mug for Franka hand clearance. |
| 10 | `coffee_push` | Coffee spout is a box instead of a cylinder. | Mug, goal, and separation match; the coffee machine is anchored behind the starting mug (instead of behind the goal) and sits farther back. |
| 11 | `dial_turn` | Same | Same. |
| 12 | `disassemble` | Peg has lower friction (`0.1` vs `1.0`) and sits slightly lower inside the nut. | Nut/peg assembly starts closer to the robot, goal sits lower above the peg, and there is no minimum separation check. |
| 13 | `door_close` | Same | Door frame range matches; target point is slightly less far inward from the frame. |
| 14 | `door_lock` | Same | Same. |
| 15 | `door_unlock` | Same | Same. |
| 16 | `door_open` | Same | Same. |
| 17 | `drawer_close` | Same | Essentially the same (cabinet sits 5 mm closer to the robot). |
| 18 | `drawer_open` | Same | Essentially the same (cabinet sits 5 mm closer to the robot). |
| 19 | `faucet_close` | Same | Same. |
| 20 | `faucet_open` | Same | Faucet spawns across twice the left-to-right width (`±10 cm` vs `±5 cm`). |
| 21 | `hammer` | Same | Same XY placement (hammer spawns slightly above the table and drops onto it). |
| 22 | `hand_insert` | Same (loaded as a separate hole-table asset) | Same cube and hole-target regions; no minimum cube-to-goal separation check. |
| 23 | `handle_press_side` | Same (common handle rotated sideways) | Same. |
| 24 | `handle_press` | Same | Handle housing sits slightly closer to the robot. |
| 25 | `handle_pull_side` | Same (common handle rotated sideways) | Same. |
| 26 | `handle_pull` | Same | Handle housing sits slightly closer to the robot. |
| 27 | `lever_pull` | Same (reversed hinge sign convention) | Same. |
| 28 | `peg_insert_side` | Same | Same peg and socket boxes, but the target point sits deeper inside the socket; no minimum peg-to-socket separation check. |
| 29 | `peg_unplug_side` | Simplified plug shape (single sphere + smaller box instead of two spheres + cylinder). | Socket sits farther back on the table with a different plug-to-socket extraction offset. |
| 30 | `pick_out_of_hole` | Same (dedicated hole-table asset) | Same fixed cylinder in the hole; airborne goal sits farther forward (closer to the hole) and has no minimum separation check. |
| 31 | `pick_place` | Same | Same (including minimum start-to-goal separation). |
| 32 | `pick_place_wall` | Same | Goal, wall, and separation match; cylinder spawns slightly closer to the robot so Franka's open hand clears the wall. |
| 33 | `plate_slide_back_side` | Free-sliding puck on the table instead of a puck constrained to a 2-axis channel. | Puck starts closer to center, receiver sits farther to the side, and the goal band is shifted farther to the opposite side. |
| 34 | `plate_slide_back` | Free-sliding puck instead of a channel-constrained puck. | Same starting puck and goal ranges. |
| 35 | `plate_slide_side` | Free-sliding puck instead of a channel-constrained puck. | Same fixture range; target sits slightly closer to the receiver opening. |
| 36 | `plate_slide` | Free-sliding puck instead of a channel-constrained puck. | Same fixture range; target sits slightly closer to the receiver opening. |
| 37 | `push_back` | Same | Same object and goal boxes; no minimum start-to-goal separation check. |
| 38 | `push` | Same | Same object and goal boxes; no minimum start-to-goal separation check. |
| 39 | `push_wall` | Same | Entire scene (cylinder, wall, and goal) is shifted closer to the robot, and the wall is centered instead of offset to the side. |
| 40 | `reach` | Same | Same distractor and goal boxes; no minimum distractor-to-goal separation check. |
| 41 | `reach_wall` | Distractor cylinder is narrower and taller (`4×4 cm` vs `6×3 cm`). | Same distractor and goal boxes, but the wall is centered instead of offset to the side; no minimum separation check. |
| 42 | `shelf_place` | Same (minor unused-class typo in `shelf.xml` does not affect PhysX). | Same block range; shelf/goal stops 5 cm closer to stay within Franka's reach; no minimum separation check. |
| 43 | `soccer` | Same | Same ball and goal boxes; target sits slightly in front of the goal mouth instead of at the goal center; no minimum separation check. |
| 44 | `stick_pull` | Stick is twice as long (`20 cm` vs `10 cm`); thermos slide range is slightly wider. | Thermos and stick share a sampled XY spot farther forward on the table instead of sampling independently; no minimum separation check. |
| 45 | `stick_push` | Stick is twice as long (`20 cm` vs `10 cm`); thermos slide range is slightly wider. | Thermos and stick share a sampled XY spot farther forward, and the goal sits farther forward and higher; no minimum separation check. |
| 46 | `sweep_into_goal` | Same (hole table explicitly sets friction to `1.0`). | Same cube and hole boxes; no minimum separation check. |
| 47 | `sweep` | Same | Same cube range; target sits slightly closer to the center line (shorter sideways sweep). |
| 48 | `window_close` | Same | Same horizontal range; window frame sits slightly lower and target is computed from a fixed frame offset. |
| 49 | `window_open` | Same | Same horizontal range; window frame sits slightly higher and target is computed from a fixed frame offset. |
