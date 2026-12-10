"""Live check of the Contact-GraspNet -> OMX frame mapping (aspire_omx/grasp.py): put the gripper on a reachable candidate in the sim and look
at where the bottle is between the fingers; then close and lift. Oracle segmentation (privileged object pose picks the bottle's points), SAM3 not used.
Needs the service:  scripts/aspire_omx_graspnet_service.sh start
    uv run --no-project --with numpy --with scipy --with requests --with opencv-python-headless --with pillow python -I scripts/aspire_omx_grasp_live.py --seed 5
"""
import argparse, os, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))
from aspire_omx.api_factory import build_api
from aspire_omx.backend import SimConfig, sample_object_xy
from aspire_omx.env_adapter import OmxAdapter
from aspire_omx.grasp import cgn_to_ee_poses
from aspire_omx.ik import DEFAULT_LIMITS, OmxIK, pose_to_matrix
from cap_harness.contracts import PointCloud, Segmentation
from cap_harness.geometry import mask_to_point_cloud, matrix_to_pose, pose_to_matrix as pose_mat
from cap_harness.providers.graspnet.client import ContactGraspNetProvider

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=5); ap.add_argument("--pad-depth", type=float, default=0.0)
ap.add_argument("--open", type=float, default=0.51, help="normalised gripper opening before the approach (0.51 ~ 0.9 rad ~ 90-98 mm gap at the tips; 0.40 ~ 80 mm touched the 70 mm bottle)")
ap.add_argument("--synthetic", action="store_true", help="skip Contact-GraspNet: build a perfectly centred Panda-convention grasp on the bottle axis (isolates the frame mapping)")
ap.add_argument("--pitch", type=float, default=30.0); ap.add_argument("--height", type=float, default=0.10, help="synthetic grasp height above the table [m]")
ap.add_argument("--retreat", type=float, default=0.08); ap.add_argument("--max-steps", type=int, default=700); ap.add_argument("--max-err-deg", type=float, default=10.0)
a = ap.parse_args()
ik_loose = OmxIK(n_random_seeds=4, pos_tol_m=0.005, rot_tol_rad=np.radians(180), rot_weight=0.01)
prov = None if a.synthetic else ContactGraspNetProvider("http://127.0.0.1:8115", timeout_s=180.0)
assert a.synthetic or prov.health(), "service not up"
ad = OmxAdapter(SimConfig(max_steps=a.max_steps), joint_limits_rad=DEFAULT_LIMITS)
try:
    xy = sample_object_xy(a.seed); obs = ad.reset({"object_xy_m": list(xy)}, seed=a.seed); api = build_api(ad)
    cam = obs.cameras["front-left"]; state = api.get_robot_state()
    def bottle(): return ad._builder.object_pose_base(ad.debug_object_pose_world(), ad._raw.link_poses_now)[:3, 3]      # PRIVILEGED
    ob = bottle()
    if a.synthetic:
        yaw = np.arctan2(ob[1], ob[0] + 0.01125); p_ = np.radians(a.pitch)
        z_g = np.array([np.cos(p_) * np.cos(yaw), np.cos(p_) * np.sin(yaw), -np.sin(p_)]); y_g = np.array([-np.sin(yaw), np.cos(yaw), 0.0]); x_g = np.cross(y_g, z_g)
        C = np.array([ob[0], ob[1], ob[2] + a.height])                  # the bottle axis at the grasp height = where the fingertip centre should be
        Tgs = np.eye(4); Tgs[:3, :3] = np.stack([x_g, y_g, z_g], axis=1); Tgs[:3, 3] = C - 0.1034 * z_g
        from types import SimpleNamespace
        gs = SimpleNamespace(ok=True, grasps=[SimpleNamespace(score=1.0, pose=matrix_to_pose(Tgs, frame="robot_base"))])
    else:
        full = Segmentation(mask=cam.depth_m > 0, label="scene", score=1.0, camera_name="front-left", frame=cam.frame)
        P = mask_to_point_cloud(cam, full, target_frame="robot_base").points
        near = (np.hypot(P[:, 0] - ob[0], P[:, 1] - ob[1]) < 0.05) & (P[:, 2] > ob[2] + 0.005)
        gs = prov.generate_grasps(PointCloud(points=P[near], frame="robot_base"), scene_point_cloud=PointCloud(points=P[::4], frame="robot_base"), max_candidates=100)
        assert gs.ok, gs.error
    best = None
    for g in gs.grasps:
        for T in cgn_to_ee_poses(pose_mat(g.pose), pad_depth_m=a.pad_depth):
            r = ik_loose.solve_ik(matrix_to_pose(T, frame="robot_base"), state)
            e = np.degrees(r.diagnostics["rot_error_rad"])
            if r.diagnostics["pos_error_m"] <= 0.005 and e <= a.max_err_deg and (best is None or g.score > best[0]):
                best = (g.score, T, r.joint_positions, e)
    print(f"seed {a.seed}: bottle at base {np.round(ob[:2], 3)}; {len(gs.grasps)} candidates; usable (<= {a.max_err_deg} deg): {'none' if best is None else 'best score %.2f, orientation error %.1f deg' % (best[0], best[3])}")
    if best is None: sys.exit(0)
    _, Tg, q_grasp, e = best
    Rg = Tg[:3, :3]
    Tpre = Tg.copy(); Tpre[:3, 3] -= a.retreat * Rg[:, 0]            # back off along the tool x (approach) axis
    rp = ik_loose.solve_ik(matrix_to_pose(Tpre, frame="robot_base"), state); q_pre = rp.joint_positions
    print(f"pre-grasp IK: pos err {rp.diagnostics['pos_error_m'] * 1000:.1f} mm, rot err {np.degrees(rp.diagnostics['rot_error_rad']):.1f} deg; approach (tool x) in base {np.round(Rg[:, 0], 2)}")
    api.set_gripper(a.open); g0 = api.get_robot_state().gripper_positions["primary"]
    ob0 = bottle()
    r1 = api.move_to_joints(q_pre, tolerance=0.02, max_steps=200); print("to pre-grasp:", r1.ok, "joint err deg", np.round(np.degrees(r1.final_errors.get("primary", np.nan)), 1), f"gripper {g0:.2f}")
    print(f"  bottle moved by the pre-grasp move: {np.linalg.norm(bottle() - ob0) * 1000:.0f} mm")
    # straight Cartesian approach pre-grasp -> grasp (the joint-space line swept the bottle away): 12 IK waypoints, each seeded by the last
    from types import SimpleNamespace
    from cap_harness.contracts import Trajectory
    Wp = [q_pre]
    for t in np.linspace(0, 1, 13)[1:]:
        Ti = Tpre.copy(); Ti[:3, 3] = (1 - t) * Tpre[:3, 3] + t * Tg[:3, 3]
        ri = ik_loose.solve_ik(matrix_to_pose(Ti, frame="robot_base"), SimpleNamespace(joint_positions={"primary": Wp[-1]}))
        assert ri.diagnostics["pos_error_m"] <= 0.005, f"approach waypoint t={t:.2f} unreachable"
        Wp.append(ri.joint_positions)
    st = api.get_robot_state()
    tr = Trajectory(joint_positions=np.array(Wp), dt_s=0.12, joint_names=st.joint_names["primary"], planner="cartesian-line", collision_aware=False, expected_start=st, arm="primary", embodiment="omx")
    r2 = ad.execute_trajectory(tr); print("approach   :", r2.ok, "joint err deg", np.round(np.degrees(r2.final_errors.get("primary", np.nan)), 1), f"| bottle moved so far {np.linalg.norm(bottle() - ob0) * 1000:.0f} mm | EE vs IK target {np.linalg.norm(pose_to_matrix(api.get_robot_state().end_effector_poses['primary'].position, api.get_robot_state().end_effector_poses['primary'].quaternion_wxyz)[:3, 3] - Tg[:3, 3]) * 1000:.1f} mm")
    s = api.get_robot_state(); Te = pose_to_matrix(s.end_effector_poses["primary"].position, s.end_effector_poses["primary"].quaternion_wxyz)
    ob = bottle(); axis_pt = np.array([ob[0], ob[1], Te[2, 3]])
    rel = Te[:3, :3].T @ (axis_pt - Te[:3, 3])
    print(f"bottle axis (at the EE height) in the end_effector frame [cm]: along approach x {rel[0] * 100:+.1f}, along jaw-closing y {rel[1] * 100:+.1f}, tool z {rel[2] * 100:+.1f}"
          f"   (bottle radius 3.5 cm; a centred grasp wants y ~ 0, z ~ 0, x between ~ -2 and +3.5)")
    rc = api.close_gripper(); gc = api.get_robot_state().gripper_positions["primary"]
    print(f"closed: gripper reading {gc:.2f} (empty closes to ~0.04; a 7 cm bottle should stop it well above that)")
    z0 = bottle()[2]; Tl = Te.copy(); Tl[:3, 3] += [0, 0, 0.06]
    rl = ik_loose.solve_ik(matrix_to_pose(Tl, frame="robot_base"), api.get_robot_state())
    if rl.diagnostics["pos_error_m"] <= 0.005:
        api.move_to_joints(rl.joint_positions, tolerance=0.02, max_steps=200); z1 = bottle()[2]
        print(f"lift 6 cm: bottle z {z0 * 100:.1f} -> {z1 * 100:.1f} cm (rise {(z1 - z0) * 100:.1f}); check_success {ad.check_success()[0]}; held = {(z1 - z0) > 0.03}")
    else:
        print("lift IK failed")
    print("steps", ad._steps, "of", a.max_steps)
finally:
    ad.close()
