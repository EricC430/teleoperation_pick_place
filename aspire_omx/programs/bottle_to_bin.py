# Pick up the bottle and drop it in the bin. A hand-written ASPIRE program: public tools only, `import math` only,
# the same surface an LLM-written program gets. Run it with scripts/aspire_omx_run.py.
import math

PROMPT = "bottle"
OPEN = 0.51          # gripper opening for a ~7 cm object (1.0 is wider than needed, 0.40 touches the bottle)
OPEN_ABOVE = 0.7     # wider when coming down from above, so the fingers clear the bottle
# Release over the bin, joint angles [deg] of joint1..4: the median of the 3 successful S10 sim closed-loop episodes at the moment
# the gripper opened (tool pitched ~38 deg UP; a level or downward wrist cannot reach above this bin).
BIN_PAN, BIN_LIFT, BIN_ELBOW, BIN_FLEX = -99.0, -25.0, -29.0, 11.0


def move(position, quaternion, label):
    r = move_to_pose(Pose(position=position, quaternion_wxyz=quaternion, frame=base), tolerance=0.02, max_steps=200)
    if not r.ok:
        print(label, "did not converge:", r.error.message if r.error else r.status)
    return r


def move_joints_smoothly(target, label):
    plan = plan_motion(target)
    if not plan.ok:
        raise ValueError(label + ": " + plan.error.message)
    r = execute_trajectory(plan.trajectory)
    if not r.ok:
        raise ValueError(label + ": " + (r.error.message if r.error else "execution failed"))


base = get_robot_state().base_frame

seg = segment_text("front-left", PROMPT)
if not seg.ok:
    raise ValueError("segmentation failed: " + seg.error.message)
target = max(seg.segmentations, key=lambda s: s.score)
print("segmentation score", round(target.score, 2))

grasps = generate_grasps("front-left", target, backend="radial", max_candidates=5)
if not grasps.ok:
    raise ValueError("no grasp: " + grasps.error.message)
g = grasps.grasps[0]
quat = g.pose.quaternion_wxyz
pre = g.metadata["pre_grasp_offset_m"]      # back along the tool, or straight up when the object is close to the base
grasp_p = [float(v) for v in g.pose.position]
print("grasp at", [round(v, 3) for v in grasp_p], "width", round(g.width_m, 3), "pitch", g.metadata["pitch_deg"], g.metadata["approach"])

set_gripper(OPEN_ABOVE if g.metadata["approach"] == "above" else OPEN)
# pre-grasp, then a straight Cartesian line to the grasp: one long joint-space move sweeps the object away
for i in (4, 3, 2, 1, 0):
    move([grasp_p[j] + pre[j] * i / 4 for j in range(3)], quat, "pre-grasp" if i == 4 else "approach")
close_gripper()
for h in (0.04, 0.08):
    move([grasp_p[0], grasp_p[1], grasp_p[2] + h], quat, "lift")

# up and back first (same pan), then swing to the bin
q = [float(v) for v in get_robot_state().joint_positions["primary"]]
up = [q[0], math.radians(BIN_LIFT), math.radians(BIN_ELBOW), math.radians(BIN_FLEX), q[4]]
move_joints_smoothly(up, "raise")
move_joints_smoothly([math.radians(BIN_PAN)] + up[1:], "swing to bin")
open_gripper()
for attempt in range(3):    # give the object time to fall and settle
    set_gripper(1.0)
result = {"grasp": grasp_p, "approach": g.metadata["approach"], "pitch_deg": g.metadata["pitch_deg"], "width_m": g.width_m}
