"""Live test of aspire_omx/ik.py against the simulator: target pose -> IK -> execute_trajectory -> compare the pose the SIM reports
(link poses from physics, independent of fk.py) with the target. Then a side-grasp approach to the bottle (privileged object pose,
test only). Run: uv run --no-project --with numpy --with scipy --with opencv-python-headless --with pillow python -I scripts/aspire_omx_ik_live.py
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))
from aspire_omx.backend import SimConfig
from aspire_omx.env_adapter import OmxAdapter
from aspire_omx.ik import DEFAULT_LIMITS, OmxIK, pose_to_matrix, fk_matrix
from cap_harness.contracts import Pose, Trajectory


def pose_of(T):
    x, y, z, w = Rot.from_matrix(T[:3, :3]).as_quat()
    return Pose(position=T[:3, 3], quaternion_wxyz=np.array([w, x, y, z]), frame="robot_base")


def ee_T(ad): s = ad.get_robot_state(); return pose_to_matrix(s.end_effector_poses["primary"].position, s.end_effector_poses["primary"].quaternion_wxyz)


PAN = np.array([-0.01125, 0.0])
def aimed(pos, pitch, roll):
    """Orientation Rz(azimuth of pos about the pan axis) Ry(pitch) Rx(roll): always inside the arm's reachable family."""
    yaw = np.arctan2(pos[1] - PAN[1], pos[0] - PAN[0])
    T = np.eye(4); T[:3, :3] = Rot.from_euler("ZYX", [yaw, pitch, roll]).as_matrix(); T[:3, 3] = pos
    return T


def move(ad, q_goal, speed=0.6):
    s = ad.get_robot_state(); q0 = s.joint_positions["primary"].copy()
    n = max(2, int(np.ceil(np.max(np.abs(q_goal - q0)) / speed / 0.1)) + 1)
    tr = Trajectory(joint_positions=np.linspace(q0, q_goal, n), dt_s=0.1, joint_names=s.joint_names["primary"], planner="linear", collision_aware=False,
                    expected_start=s, arm="primary", embodiment="omx")
    return ad.execute_trajectory(tr)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=3); ap.add_argument("--max-steps", type=int, default=320); ap.add_argument("--ideal", action="store_true")
    a = ap.parse_args()
    cfg = SimConfig(max_steps=a.max_steps)
    if a.ideal: cfg.ideal_servo()
    ad = OmxAdapter(cfg, joint_limits_rad=DEFAULT_LIMITS)
    ik = OmxIK(); fails = []
    try:
        ad.reset({"object_xy_m": [0.24, -0.02]}, seed=a.seed)
        s0 = ad.get_robot_state(); q0 = s0.joint_positions["primary"].copy(); T0 = ee_T(ad)
        print("start q [deg]", np.round(np.degrees(q0), 1), "ee pos in base", np.round(T0[:3, 3], 3))
        # own FK vs the sim's pose at the start
        print(f"fk.py vs sim EE position at start: {np.linalg.norm(fk_matrix(q0)[:3, 3] - T0[:3, 3]) * 1000:.1f} mm")

        print("\nA) position offsets from the current pose (orientation kept)")
        for d in ([0.03, 0, 0], [0, 0.04, 0], [0, 0, -0.03], [-0.03, -0.03, 0.02]):
            Tc = ee_T(ad); _, pc, rc = Rot.from_matrix(Tc[:3, :3]).as_euler("ZYX")
            Tg = aimed(Tc[:3, 3] + d, pc, rc)          # keep pitch and roll, follow the new azimuth
            r = ik.solve_ik(pose_of(Tg), ad.get_robot_state())
            if not r.ok:
                print("  IK failed:", r.error.message); fails.append(f"IK {d}"); continue
            res = move(ad, r.joint_positions)
            Tn = ee_T(ad)
            print("    goal q", np.round(np.degrees(r.joint_positions), 1), "reached", np.round(np.degrees(ad.get_robot_state().joint_positions["primary"]), 1))
            e = np.linalg.norm(Tn[:3, 3] - Tg[:3, 3]) * 1000
            er = np.degrees(np.linalg.norm(Rot.from_matrix(Tn[:3, :3] @ Tg[:3, :3].T).as_rotvec()))
            print(f"  d={d}: ik pos err {r.diagnostics['pos_error_m']*1000:.1f} mm | sim EE vs target {e:.1f} mm, {er:.1f} deg | joint err {np.degrees(res.final_errors['primary']):.1f} deg")
            if e > 15: fails.append(f"A {d} {e:.0f} mm")

        print("\nB) side-grasp approach to the bottle (privileged pose, test only)")
        obj = ad._builder.object_pose_base(ad.debug_object_pose_world(), ad._raw.link_poses_now)
        ob = obj[:3, 3]; print("  bottle origin in base", np.round(ob, 3), "| bottle z-axis in base", np.round(obj[:3, 2], 2))
        ax = np.array([-0.01125, 0.0]); yaw = np.arctan2(ob[1] - ax[1], ob[0] - ax[0]); rad = np.array([np.cos(yaw), np.sin(yaw)])
        R = Rot.from_euler("z", yaw).as_matrix()
        for label, back, dz in (("pre-grasp 8 cm short", 0.08, 0.07), ("grasp", 0.0, 0.07)):
            pos = np.r_[ob[:2] - rad * back, ob[2] + dz]
            Tg = aimed(pos, np.radians(30), 0.0)
            r = ik.solve_ik(pose_of(Tg), ad.get_robot_state())
            if not r.ok:
                print(f"  {label}: IK failed: {r.error.message}"); fails.append(label); break
            res = move(ad, r.joint_positions); Tn = ee_T(ad)
            ob_now = ad._builder.object_pose_base(ad.debug_object_pose_world(), ad._raw.link_poses_now)[:3, 3]
            print(f"  {label}: sim EE vs target {np.linalg.norm(Tn[:3,3]-Tg[:3,3])*1000:.1f} mm | EE-to-bottle horizontal {np.linalg.norm(Tn[:2,3]-ob_now[:2])*100:.1f} cm, height over bottle origin {(Tn[2,3]-ob_now[2])*100:.1f} cm | bottle moved {np.linalg.norm(ob_now-ob)*1000:.0f} mm")
        ad.set_gripper(0.0)
        ob_end = ad._builder.object_pose_base(ad.debug_object_pose_world(), ad._raw.link_poses_now)[:3, 3]
        print(f"  gripper closed: reading {ad.get_robot_state().gripper_positions['primary']:.2f}; bottle moved {np.linalg.norm(ob_end-ob)*1000:.0f} mm; steps {ad._steps}/{a.max_steps}")
    finally:
        ad.close()
    print("\nFAILED:", fails if fails else "none"); sys.exit(1 if fails else 0)


main()
