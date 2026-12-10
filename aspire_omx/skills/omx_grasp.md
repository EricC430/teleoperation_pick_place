---
name: omx-grasp
description: What a program for the 5-DOF OMX arm must do differently from the Panda skills in ASPIRE's library - reachable orientations, the radial grasp backend, Cartesian approach, and the release pose over the bin.
---

# OMX-F (5 joints): pick and drop in the bin

Reference program: `aspire_omx/programs/bottle_to_bin.py`. Evidence and numbers: `docs/worklog/2026-12-10_aspire_omx_pipeline.md`.
Verified in simulation only, with one object (a 23 cm bottle, 7 cm wide).

## What the arm cannot do

The tool's x axis (the approach direction) must lie in the vertical plane through the pan axis (x = -0.01125, y = 0 in `robot_base`)
and the target point. **No sideways approach, no arbitrary orientation.** `solve_ik` is exact and returns `ik_unreachable` otherwise.
A reachable orientation is `Rz(yaw) Ry(pitch) Rx(roll)` with `yaw = atan2(y, x + 0.01125)`; positive pitch points the tool down.

## Grasping

- Use `generate_grasps("front-left", mask, backend="radial")`. Do not use `contact-graspnet`: ~9 % of its candidates are within 10 deg of reachable.
- A radial candidate's pose is the `end_effector_link` pose itself: pass it to `move_to_pose`. Pre-grasp = `approach_distance_m` back along tool x.
- Open to `set_gripper(0.51)` for a 7 cm object; 0.40 touches it.
- **Approach in short Cartesian steps** (4 x 2 cm). One joint-space move sweeps the object away.
- For a tall object grasp **above the centre of mass** so it hangs. At mid height it swung in the jaws and slipped out during the lift.
- The fingertips must go **past** the object's axis (~2 cm), or the pads squeeze a round object out forward.

## Known limit: objects close to the base (r < ~22 cm)

The pre-grasp 8 cm back has only a backward (over-the-shoulder) IK solution there and the arm does not get to it (0 of 6 in the
baseline). The grasp pose itself is reachable. Check that `solve_ik` returns |joint1 - yaw| and |joint5| small before moving.

## Carrying to the bin

A level or downward wrist cannot reach above the bin. Use joint goals with `plan_motion` + `execute_trajectory`:
first raise at the current pan to joint2..4 = (-25, -29, 11) deg, then swing joint1 to -99 deg, then `open_gripper()`.

## Program rules that bit

- No names starting with `_` (the validator rejects the whole program), including `for _ in ...`.
- Only `import math`.
