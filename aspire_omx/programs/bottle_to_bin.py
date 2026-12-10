# Pick up the bottle and drop it in the bin. A hand-written ASPIRE program: public tools only, `import math` only,
# the same surface an LLM-written program gets. Run it with scripts/aspire_omx_run.py.
import math

PROMPT = "bottle"
OPEN = 0.51          # gripper opening for a ~7 cm object (1.0 is wider than needed, 0.40 touches the bottle)
# Release over the bin, joint angles [deg] of joint1..4: the median of the 3 successful S10 sim closed-loop episodes at the moment
# the gripper opened (tool pitched ~38 deg UP; a level or downward wrist cannot reach above this bin).
BIN_PAN, BIN_LIFT, BIN_ELBOW, BIN_FLEX = -99.0, -25.0, -29.0, 11.0


def tool_x(q):
    w, x, y, z = q
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


def offset(position, direction, distance):
    return [float(position[i]) + distance * direction[i] for i in range(3)]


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
approach = tool_x(quat)
grasp_p = [float(v) for v in g.pose.position]
print("grasp at", [round(v, 3) for v in grasp_p], "width", round(g.width_m, 3), "pitch", g.metadata["pitch_deg"])

set_gripper(OPEN)
move(offset(grasp_p, approach, -g.approach_distance_m), quat, "pre-grasp")
# approach along a straight Cartesian line: one long joint-space move sweeps the object away
for i in (3, 2, 1, 0):
    move(offset(grasp_p, approach, -g.approach_distance_m * i / 4), quat, "approach")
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
result = {"grasp": grasp_p, "pitch_deg": g.metadata["pitch_deg"], "width_m": g.width_m}
