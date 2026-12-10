"""Live test of ASPIRE's own CapApi on the OMX sim: move_to_pose (our IK + ASPIRE's joint interpolation), gripper, go_home, check_success.
    uv run --no-project --with numpy --with scipy --with opencv-python-headless --with pillow python -I scripts/aspire_omx_api_live.py [--ideal]
"""
import argparse, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))
from aspire_omx.api_factory import build_api
from aspire_omx.backend import SimConfig
from aspire_omx.env_adapter import OmxAdapter
from aspire_omx.ik import DEFAULT_LIMITS, pose_to_matrix
from cap_harness.contracts import Pose

ap = argparse.ArgumentParser(); ap.add_argument("--ideal", action="store_true"); ap.add_argument("--max-steps", type=int, default=400); a = ap.parse_args()
cfg = SimConfig(max_steps=a.max_steps)
if a.ideal: cfg.ideal_servo()
ad = OmxAdapter(cfg, joint_limits_rad=DEFAULT_LIMITS); fails = []
def check(n, ok, d=""):
    print(("  PASS " if ok else "  FAIL ") + n + (f"  [{d}]" if d else "")); (None if ok else fails.append(n))
def used(l): print(f"    [steps used so far: {ad._steps}] after {l}")
def ee(api): p = api.get_robot_state().end_effector_poses["primary"]; return p.position.copy(), p
try:
    ad.reset({"object_xy_m": [0.24, -0.02]}, seed=3)
    api = build_api(ad)
    p0, pose0 = ee(api); print("start EE", np.round(p0, 3), "| providers", sorted(api.configured_providers))
    tgt = Pose(position=p0 + np.array([0.03, 0.0, -0.03]), quaternion_wxyz=pose0.quaternion_wxyz, frame="robot_base")
    plan = api.plan_motion(tgt)
    check("plan_motion (IK + joint interpolation) ok", plan.ok, plan.error.message if plan.error else f"{plan.trajectory.planner}, {len(plan.trajectory.joint_positions)} waypoints, dt {plan.trajectory.dt_s:.3f}, collision_aware={plan.trajectory.collision_aware}")
    r = api.move_to_pose(tgt, tolerance=0.01, max_steps=120)
    used('move_to_pose'); p1, _ = ee(api); e = np.linalg.norm(p1 - tgt.position) * 1000
    check("move_to_pose reaches the target within 10 mm", r.ok and e < 10, f"ok={r.ok} status={getattr(r.status, 'value', r.status)} err {e:.1f} mm, steps {r.steps_executed}" + (f", {r.error.message}" if r.error else ""))
    bad = Pose(position=np.array([0.9, 0.0, 0.1]), quaternion_wxyz=pose0.quaternion_wxyz, frame="robot_base")
    rb = api.move_to_pose(bad); check("an unreachable pose is refused with a typed error", (not rb.ok) and rb.error is not None, rb.error.code.value if rb.error else "")
    used('unreachable'); rg = api.close_gripper(); g = api.get_robot_state().gripper_positions["primary"]; check("close_gripper", g < 0.3, f"reading {g:.2f}")
    rg = api.open_gripper(); g = api.get_robot_state().gripper_positions["primary"]; check("open_gripper", g > 0.2, f"reading {g:.2f}")
    used('open'); rh = api.go_home(); ph, _ = ee(api); check("go_home returns near the start pose", rh.ok and np.linalg.norm(ph - p0) < 0.02, f"ok={rh.ok}, {np.linalg.norm(ph - p0) * 1000:.1f} mm" + (f", {rh.error.message}" if rh.error else ""))
    print("check_success:", ad.success_details(), "| steps", ad._steps, "of", a.max_steps)
finally:
    ad.close()
print("\nFAILED:", fails if fails else "none"); sys.exit(1 if fails else 0)
