"""How many Contact-GraspNet candidates can the 5-DOF OMX reach? (measurement, 2026-12-10)

Per bottle placement: reset the sim -> front-left RGB-D -> point cloud in robot_base -> Contact-GraspNet service (127.0.0.1:8115, see
docs below) -> every candidate mapped to an OMX end_effector_link pose -> OmxIK.solve_ik from the reset joint state.

ORACLE SEGMENTATION: SAM3 is not available (gated weights), so the bottle's points are picked with the PRIVILEGED object pose
(points within RADIUS of the bottle axis, above the table). That replaces SAM3 only for this measurement; never use it in a program.

Frame mapping (assumptions, 未確認 where marked):
  Contact-GraspNet frame after ASPIRE's Rz(90) fix (client.py): z = approach, y = jaw closing axis; fingertip centre = origin + 0.1034 m * z
  (utils.build_6d_grasp: origin = contact - gripper_depth * approach).
  OMX end_effector_link: x = approach (the tool x of fk.py), jaws close along link5 y (URDF gripper joints at y=+0.0075/-0.0108, axis z).
  => R_ee = [z_g, y_g, -x_g]; the jaw pair is symmetric, so the 180-degree flip about the approach axis is also tried.
  [未確認] that end_effector_link's origin is the fingertip centre; the candidate width is NOT checked against the OMX jaw opening.
Run (service up):  uv run --no-project --with numpy --with scipy --with requests --with opencv-python-headless --with pillow python -I scripts/aspire_omx_grasp_reach.py
"""
import argparse, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))
from aspire_omx.backend import SimConfig, sample_object_xy
from aspire_omx.env_adapter import OmxAdapter
from aspire_omx.ik import DEFAULT_LIMITS, OmxIK
from cap_harness.contracts import PointCloud, Pose, Segmentation
from cap_harness.geometry import mask_to_point_cloud, pose_to_matrix, matrix_to_pose
from cap_harness.providers.graspnet.client import ContactGraspNetProvider

TCP_DEPTH = 0.1034
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=8); ap.add_argument("--radius", type=float, default=0.05); ap.add_argument("--max-candidates", type=int, default=200); ap.add_argument("--debug", action="store_true")
a = ap.parse_args()
FLIP = Rot.from_euler("x", 180, degrees=True).as_matrix()
ik = OmxIK(n_random_seeds=4, pos_tol_m=0.005, rot_tol_rad=np.radians(180), rot_weight=0.01);   # loose on purpose: errors are binned below
THR = (1, 5, 10, 15, 30)   # orientation error thresholds [deg] at position error <= 5 mm
prov = ContactGraspNetProvider("http://127.0.0.1:8115", timeout_s=180.0)
assert prov.health(), "Contact-GraspNet service is not answering on :8115"
rows = []; ALL_OFF = []; ALL_ELEV = []; ALL_ERR = []
for seed in range(a.n):
    ad = OmxAdapter(SimConfig(max_steps=6), joint_limits_rad=DEFAULT_LIMITS)
    try:
        xy = sample_object_xy(seed)
        obs = ad.reset({"object_xy_m": list(xy)}, seed=seed)
        cam = obs.cameras["front-left"]; state = ad.get_robot_state()
        ob = ad._builder.object_pose_base(ad.debug_object_pose_world(), ad._raw.link_poses_now)[:3, 3]      # PRIVILEGED, oracle mask only
        full = Segmentation(mask=cam.depth_m > 0, label="scene", score=1.0, camera_name="front-left", frame=cam.frame)
        scene = mask_to_point_cloud(cam, full, target_frame="robot_base")
        P = scene.points
        near = (np.hypot(P[:, 0] - ob[0], P[:, 1] - ob[1]) < a.radius) & (P[:, 2] > ob[2] + 0.005)
        print(f"\nseed {seed}: bottle at base ({ob[0]:.3f}, {ob[1]:.3f}), r={np.hypot(ob[0] + 0.01125, ob[1]) * 100:.0f} cm | scene {len(P)} pts, bottle pts {near.sum()}")
        if a.debug:
            Q = P[near]; print("  bottle pts bbox min", np.round(Q.min(0), 3), "max", np.round(Q.max(0), 3), "| bottle origin", np.round(ob, 3))
        if near.sum() < 30:
            print("  too few bottle points in the depth image; skipped"); rows.append((seed, 0, 0, 0, 0, 0)); continue
        sub = np.arange(len(P))[::4]
        gs = prov.generate_grasps(PointCloud(points=P[near], frame="robot_base"), scene_point_cloud=PointCloud(points=P[sub], frame="robot_base"), max_candidates=a.max_candidates)
        if not gs.ok:
            print("  no grasps:", gs.error.message); rows.append((seed, int(near.sum()), 0, 0, 0, 0)); continue
        table_z = ob[2]; n_all = len(gs.grasps); n_above = 0; errs = []
        for g in gs.grasps:
            T = pose_to_matrix(g.pose); Rg = T[:3, :3]
            tcp = T[:3, 3] + TCP_DEPTH * Rg[:, 2]
            R_ee = np.stack([Rg[:, 2], Rg[:, 1], -Rg[:, 0]], axis=1)
            above = bool(tcp[2] >= table_z + 0.01)       # tip above the table top (approach direction is NOT filtered)
            n_above += above
            best_e = None
            for Rm in (R_ee, R_ee @ FLIP):
                Te = np.eye(4); Te[:3, :3] = Rm; Te[:3, 3] = tcp
                r = ik.solve_ik(matrix_to_pose(Te, frame="robot_base"), state)
                d = r.diagnostics
                if d.get("pos_error_m", 1) <= 0.005 and (best_e is None or d["rot_error_rad"] < best_e[0]):
                    best_e = (d["rot_error_rad"], float(np.degrees(np.arcsin(np.clip(-Rm[2, 0], -1, 1)))), g.score)
            errs.append((above, best_e))
            rad = np.array([tcp[0] + 0.01125, tcp[1], 0.0]); rad /= np.linalg.norm(rad); nrm = np.array([-rad[1], rad[0], 0.0])
            ALL_OFF.append(float(np.degrees(np.arcsin(np.clip(abs(Rg[:, 2] @ nrm), 0, 1))))); ALL_ELEV.append(float(np.degrees(np.arcsin(-Rg[2, 2]))))
            ALL_ERR.append(float(np.degrees(best_e[0])) if best_e else float("nan"))
        n_pos = sum(1 for _, e in errs if e is not None)
        cnt = {t: sum(1 for ab, e in errs if ab and e is not None and np.degrees(e[0]) <= t) for t in THR}
        print(f"  candidates {n_all}; above table {n_above}; position reachable (<=5 mm) {n_pos}; above table AND orientation error <= " + ", ".join(f"{t} deg: {cnt[t]}" for t in THR))
        good = [e for ab, e in errs if ab and e is not None and np.degrees(e[0]) <= 10]
        if good: print(f"  with <=10 deg: tool pitch [deg, + = down] min {min(e[1] for e in good):.0f} max {max(e[1] for e in good):.0f}; best score {max(e[2] for e in good):.2f}")
        n_ok_above = cnt[10]; n_ok_strict = cnt[1]
        rows.append((seed, int(near.sum()), n_all, n_above, n_ok_above, n_ok_strict))
    finally:
        ad.close()
o, el, er = np.array(ALL_OFF), np.array(ALL_ELEV), np.array(ALL_ERR)
print(f"\nall {len(o)} candidates: approach angle OUT of the vertical plane through the pan axis and the tip [deg]: p10 {np.percentile(o,10):.0f} p25 {np.percentile(o,25):.0f} median {np.median(o):.0f} p75 {np.percentile(o,75):.0f} (0 = radial/vertical = what 5 joints can do)")
print(f"approach elevation [deg, + = pointing down]: p10 {np.percentile(el,10):.0f} median {np.median(el):.0f} p90 {np.percentile(el,90):.0f}; share with out-of-plane <= 10 deg: {np.mean(o <= 10) * 100:.0f}%, <= 20 deg: {np.mean(o <= 20) * 100:.0f}%")
print(f"IK orientation error at the exact position [deg]: min {np.nanmin(er):.1f} p10 {np.nanpercentile(er,10):.1f} median {np.nanmedian(er):.1f}")
print("\nseed  bottle_pts  candidates  above_table  ok<=10deg  ok<=1deg(strict)")
for r in rows: print("  %2d  %9d  %10d  %11d  %9d  %15d" % r)
tot = sum(r[2] for r in rows); print(f"TOTAL candidates {tot}; <=10 deg: {sum(r[4] for r in rows)} (placements with >=1: {sum(1 for r in rows if r[4] > 0)}/{len(rows)}); <=1 deg strict: {sum(r[5] for r in rows)} (placements with >=1: {sum(1 for r in rows if r[5] > 0)}/{len(rows)})")
