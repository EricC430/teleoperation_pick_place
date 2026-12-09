"""Offline checks of aspire_omx/ik.py (no simulator): FK->IK round trip, 5-DOF orientation limit, projection, reach sweep.
    uv run --no-project --with numpy --with scipy python -I scripts/aspire_omx_check_ik.py
"""
import sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(Path.home() / "ASPIRE/src")]   # python -I ignores PYTHONPATH
from aspire_omx.embodiment import BASE_FRAME
from aspire_omx.ik import OmxIK, fk_matrix, pose_to_matrix
from cap_harness.contracts import Pose

fails = []
def check(name, ok, info=""):
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{info}]" if info else "")); (None if ok else fails.append(name))

def pose_of(T):
    x, y, z, w = Rot.from_matrix(T[:3, :3]).as_quat()
    return Pose(position=T[:3, 3], quaternion_wxyz=np.array([w, x, y, z]), frame=BASE_FRAME)
def state(q): return SimpleNamespace(joint_positions={"primary": np.asarray(q, float)})

ik = OmxIK(); rng = np.random.default_rng(1)
lo = np.radians([-60, -110, -10, -10, -60]); hi = np.radians([60, 0, 100, 100, 60])

# 1) round trip, solver started from a perturbed state (as in use: the seed is the arm's current configuration)
n_ok = 0; dts = []; jd = []
for _ in range(100):
    q = rng.uniform(lo, hi); T = fk_matrix(q)
    t0 = time.time(); r = ik.solve_ik(pose_of(T), state(q + rng.normal(0, 0.15, 5))); dts.append(time.time() - t0)
    if r.ok:
        e = np.linalg.norm(fk_matrix(r.joint_positions)[:3, 3] - T[:3, 3]); n_ok += e < 0.002
        jd.append(np.linalg.norm(r.joint_positions - q))
check("round trip: reachable poses solved", n_ok >= 98, f"{n_ok}/100, median {np.median(dts)*1000:.0f} ms, max {max(dts)*1000:.0f} ms, joint dist to origin q median {np.median(jd):.2f} rad")

# 2) orientation the arm cannot make: yaw the tool 15 deg away from the radial plane
q = np.radians([20, -60, 50, 60, 10]); T = fk_matrix(q)
Tb = T.copy(); Tb[:3, :3] = Rot.from_euler("z", 15, degrees=True).as_matrix() @ T[:3, :3]
r = ik.solve_ik(pose_of(Tb), state(q))
check("off-plane orientation is refused, not substituted", (not r.ok) and r.error.code.value == "ik_unreachable", r.error.message if r.error else "solved?!")
msg_ok = "orientation" in r.error.message
check("the refusal names the orientation, not the position", msg_ok and r.error.details["position_reachable"] is True, r.error.message)
pn, qn = ik.nearest_reachable(pose_of(Tb), state(q)); Tn = fk_matrix(qn)
tilt = np.degrees(np.linalg.norm(Rot.from_matrix(Tn[:3, :3] @ Tb[:3, :3].T).as_rotvec()))
check("nearest_reachable: same position (<2 mm), orientation off by less than the 15 deg asked", np.linalg.norm(Tn[:3, 3] - Tb[:3, 3]) < 0.002 and tilt < 15.0, f"{np.linalg.norm(Tn[:3,3]-Tb[:3,3])*1000:.1f} mm, {tilt:.1f} deg")
rn = ik.solve_ik(pn, state(q)); check("the nearest pose is solvable", rn.ok)

# 3) unreachable position, wrong frame, wrong arm
far = T.copy(); far[:3, 3] = [1.0, 0.0, 0.2]
r = ik.solve_ik(pose_of(far), state(q)); check("1 m away is unreachable", not r.ok and r.error.code.value == "ik_unreachable", r.error.message if r.error else "")
r = ik.solve_ik(Pose(position=T[:3, 3], quaternion_wxyz=np.array([1., 0, 0, 0]), frame="world"), state(q)); check("wrong frame refused", not r.ok and r.error.code.value == "invalid_request")
r = ik.solve_ik(pose_of(T), state(q), arm="left"); check("unknown arm refused", not r.ok and r.error.code.value == "invalid_request")

# 4) the task's grasps: side grasp (tool x horizontal, radially) and top-down (tool x down), over the bottle's reach range
def grasp(r_m, z, down, yaw_deg):
    yaw = np.radians(yaw_deg); R = Rot.from_euler("zy", [yaw, 90 if down else 0], degrees=[False, True][0:0] or False) if False else None
    R = Rot.from_euler("z", yaw).as_matrix() @ Rot.from_euler("y", np.radians(90 if down else 0)).as_matrix()
    ax = -0.01125
    return np.block([[R, np.array([[ax + r_m * np.cos(yaw)], [r_m * np.sin(yaw)], [z]])], [np.zeros((1, 3)), np.ones((1, 1))]])
q_home = np.radians([0, -60, 50, 60, 0])
for name, down in (("side grasp", False), ("top-down grasp", True)):
    rs = []
    for r_m in np.arange(0.14, 0.40, 0.02):
        ok = any(ik.solve_ik(pose_of(grasp(r_m, z, down, 0.0)), state(q_home)).ok for z in (0.03, 0.06, 0.10))
        rs.append(ok)
    print(f"  {name}: reachable at r = {', '.join(f'{r:.2f}' for r, o in zip(np.arange(0.14, 0.40, 0.02), rs) if o) or 'none'} m (z in 3/6/10 cm)")
print("\nFAILED:", fails) if fails else print("\nALL CHECKS PASSED")
sys.exit(1 if fails else 0)
