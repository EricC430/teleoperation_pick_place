"""First end-to-end run on the sim: SAM3 -> point cloud -> Contact-GraspNet -> 5-DOF filter -> approach -> grasp -> lift -> carry to the bin -> release.
NOT an ASPIRE program (no LLM): a fixed script that calls ASPIRE's CapApi, to see which stage fails first. Services needed:
  scripts/aspire_omx_sam3_service.sh start ; scripts/aspire_omx_graspnet_service.sh start
Privileged data (object pose) is used ONLY to score (hold, success) and to place the bin target. Collision checking: none.
    uv run --no-project --with numpy --with scipy --with requests --with opencv-python-headless --with pillow python -I scripts/aspire_omx_pipeline.py --seeds 0,1,2,5
"""
import argparse, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))
from aspire_omx.api_factory import build_api
from aspire_omx.backend import SimConfig, sample_object_xy
from aspire_omx.env_adapter import OmxAdapter
from aspire_omx.grasp import cgn_to_ee_poses
from aspire_omx.ik import DEFAULT_LIMITS, OmxIK, pose_to_matrix
from cap_harness.contracts import Trajectory
from cap_harness.geometry import matrix_to_pose, pose_to_matrix as pose_mat
from cap_harness.providers.graspnet.client import ContactGraspNetProvider
from cap_harness.providers.sam3.client import Sam3Provider

sys.path.insert(0, str(REPO / "sim")); import scene_constants as SC

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0,1,2,5"); ap.add_argument("--prompt", default="bottle")
ap.add_argument("--tiers", default="1,10,20,30", help="orientation-error tiers [deg] tried in order; ASPIRE's own contract is exact (~1 deg)")
ap.add_argument("--open", type=float, default=0.51); ap.add_argument("--max-steps", type=int, default=900); ap.add_argument("--tries", type=int, default=3)
a = ap.parse_args(); TIERS = [float(t) for t in a.tiers.split(",")]
ik = OmxIK(n_random_seeds=4, pos_tol_m=0.005, rot_tol_rad=np.radians(180), rot_weight=0.01)
sam = Sam3Provider("http://127.0.0.1:8114", timeout_s=300.0); cgn = ContactGraspNetProvider("http://127.0.0.1:8115", timeout_s=300.0)
assert sam.health() and cgn.health(), "start both services first"


def run(seed):
    R = {"seed": seed}; ad = OmxAdapter(SimConfig(max_steps=a.max_steps), joint_limits_rad=DEFAULT_LIMITS)
    try:
        xy = sample_object_xy(seed); ad.reset({"object_xy_m": list(xy)}, seed=seed)
        api = build_api(ad, segmentation_provider=sam, grasp_providers={"contact-graspnet": cgn})
        W2B = lambda T: np.linalg.inv(ad._builder.base_pose(ad._raw.link_poses_now)) @ T
        bottle = lambda: ad._builder.object_pose_base(ad.debug_object_pose_world(), ad._raw.link_poses_now)[:3, 3]      # PRIVILEGED (scoring)
        ee = lambda: (lambda p: pose_to_matrix(p.position, p.quaternion_wxyz))(api.get_robot_state().end_effector_poses["primary"])
        def follow(W):
            st = api.get_robot_state()
            return ad.execute_trajectory(Trajectory(joint_positions=np.array(W), dt_s=0.12, joint_names=st.joint_names["primary"], planner="cartesian-line",
                                                    collision_aware=False, expected_start=st, arm="primary", embodiment="omx"))
        def line(T0, T1, q0, n=12):
            W = [q0]
            for t in np.linspace(0, 1, n + 1)[1:]:
                Ti = T0.copy(); Ti[:3, 3] = (1 - t) * T0[:3, 3] + t * T1[:3, 3]
                r = ik.solve_ik(matrix_to_pose(Ti, frame="robot_base"), SimpleNamespace(joint_positions={"primary": W[-1]}))
                if r.diagnostics["pos_error_m"] > 0.005: return None
                W.append(r.joint_positions)
            return W
        # 1) segment
        seg = api.segment_text("front-left", a.prompt)
        if not seg.ok: R["fail"] = "segmentation: " + seg.error.message; return R
        top = max(seg.segmentations, key=lambda s: s.score); R["seg_score"] = round(top.score, 2)
        # 2) grasps
        gs = api.generate_grasps("front-left", top, backend="contact-graspnet", max_candidates=100)
        if not gs.ok: R["fail"] = "grasp generation: " + gs.error.message; return R
        R["n_cand"] = len(gs.grasps); state = api.get_robot_state()
        # 3) filter by 5-DOF reachability
        rows = []
        for g in gs.grasps:
            best = None
            for T in cgn_to_ee_poses(pose_mat(g.pose)):
                r = ik.solve_ik(matrix_to_pose(T, frame="robot_base"), state); d = r.diagnostics
                if d["pos_error_m"] <= 0.005 and (best is None or d["rot_error_rad"] < best[0]): best = (d["rot_error_rad"], T, r.joint_positions)
            if best: rows.append((np.degrees(best[0]), g.score, best[1], best[2]))
        R["n_tier"] = {t: sum(1 for r in rows if r[0] <= t) for t in TIERS}
        ob0 = bottle(); tried = 0
        for tier in TIERS:
            cands = sorted([r for r in rows if r[0] <= tier], key=lambda r: -r[1])
            for err, score, Tg, q_grasp in cands[:a.tries]:
                tried += 1; Rg = Tg[:3, :3]; Tpre = Tg.copy(); Tpre[:3, 3] -= 0.08 * Rg[:, 0]
                rp = ik.solve_ik(matrix_to_pose(Tpre, frame="robot_base"), api.get_robot_state())
                if rp.diagnostics["pos_error_m"] > 0.005: continue
                Wp = line(Tpre, Tg, rp.joint_positions)
                if Wp is None: continue
                api.set_gripper(a.open); api.move_to_joints(rp.joint_positions, tolerance=0.03, max_steps=200)
                follow(Wp); moved = float(np.linalg.norm(bottle() - ob0) * 1000)
                Te0 = ee(); axis = np.array([bottle()[0], bottle()[1], Te0[2, 3]]); rel = Te0[:3, :3].T @ (axis - Te0[:3, 3])
                R['axis_in_ee_cm'] = [round(float(v) * 100, 1) for v in rel]          # bottle axis in the end_effector frame before closing: x approach, y closing, z
                api.close_gripper(); g_read = api.get_robot_state().gripper_positions["primary"]
                R.update(tier=tier, err_deg=round(float(err), 1), score=round(score, 2), pushed_mm=round(moved), grip_reading=round(g_read, 2))
                # 4) lift 8 cm
                Te = ee(); z0 = bottle()[2]; Tl = Te.copy(); Tl[:3, 3] += [0, 0, 0.08]
                Wl = line(Te, Tl, api.get_robot_state().joint_positions["primary"], n=6)
                if Wl is None: R["fail"] = "lift IK"; return R
                follow(Wl); rise = float(bottle()[2] - z0); R["rise_cm"] = round(rise * 100, 1); held = rise > 0.04    # the gripper reading is not a reliable cue: a neck grasp closes to ~0.12
                R["held"] = bool(held)
                if not held: R["fail"] = "not held after close+lift"; return R
                # 5) carry to the bin and release
                bin_w = np.array([SC.BIN_CENTER_X, SC.BIN_CENTER_Y, 1.0]); Tw = np.eye(4); Tw[:3, 3] = [SC.BIN_CENTER_X, SC.BIN_CENTER_Y, SC.BIN_BASE_Z + SC.BIN_HEIGHT + 0.06]
                Pb = W2B(Tw)[:3, 3]; delta = ee()[2, 3] - bottle()[2]; tgt = Pb.copy(); tgt[2] += delta       # bottle bottom ~6 cm above the rim
                Tc = ee(); eul = Rot.from_matrix(Tc[:3, :3]).as_euler("ZYX"); placed = None
                for pitch in (eul[1], np.radians(30), np.radians(60), np.radians(0)):
                    yaw = np.arctan2(tgt[1], tgt[0] + 0.01125); Tp = np.eye(4); Tp[:3, :3] = Rot.from_euler("ZYX", [yaw, pitch, eul[2]]).as_matrix(); Tp[:3, 3] = tgt
                    rr = ik.solve_ik(matrix_to_pose(Tp, frame="robot_base"), api.get_robot_state())
                    if rr.diagnostics["pos_error_m"] <= 0.005: placed = (rr.joint_positions, np.degrees(pitch), np.degrees(rr.diagnostics["rot_error_rad"])); break
                if placed is None: R["fail"] = "bin pose unreachable"; return R
                R["place_pitch"], R["place_rot_err"] = round(float(placed[1])), round(float(placed[2]), 1)
                q_now = api.get_robot_state().joint_positions["primary"]; r5 = follow(np.linspace(q_now, placed[0], 24)); R["carry_joint_err_deg"] = round(float(np.degrees(r5.final_errors.get("primary", 0))), 1)
                api.open_gripper()
                for _ in range(10): ad._advance(ad._q_target, ad._grip_target)          # let it fall and settle
                ok, d = ad.success_details(); R["success"] = bool(ok); R["final"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}; return R
        R["fail"] = f"no candidate passed IK + approach (tried {tried}); counts per tier {R['n_tier']}"
        return R
    except Exception as e:
        R["fail"] = f"exception {type(e).__name__}: {e}"; return R
    finally:
        R["steps"] = ad._steps; ad.close()


out = []
for s in [int(x) for x in a.seeds.split(",")]:
    r = run(s); out.append(r); print(r, flush=True)
print("\n=== summary"); print(f"placements {len(out)}; success {sum(1 for r in out if r.get('success'))}; held {sum(1 for r in out if r.get('held'))}; had >=1 candidate in some tier {sum(1 for r in out if any(v for v in r.get('n_tier', {}).values()))}")
for r in out: print(f"  seed {r['seed']}: cand {r.get('n_cand')} per-tier {r.get('n_tier')} -> {'SUCCESS' if r.get('success') else ('held, not in bin' if r.get('held') else 'FAIL: ' + str(r.get('fail')))}")
