"""End-to-end smoke test of aspire_omx.OmxAdapter: really launches the Isaac render server + physics (about a minute), then
reset -> hold still -> execute_trajectory (joint1 sweep) -> set_gripper close/open -> close.

  uv run --no-project --with numpy --with scipy --with opencv-python-headless python -I scripts/aspire_omx_smoke.py [--ideal] [--no-delay]

Prints what it checks; exits non-zero on a failed check. Output of the run: ~/isaaclab_volume/aspire_omx_runs/<run_id>/
(logs/, render/, phys/physics_log.json). The files are written by the container as root: remove them with
`docker exec isaac-lab rm -rf /workspace/test_isaaclab/aspire_omx_runs/<run_id>`.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))   # python -I ignores PYTHONPATH

from aspire_omx.backend import SimConfig  # noqa: E402
from aspire_omx.env_adapter import OmxAdapter  # noqa: E402

from cap_harness.contracts import ArmCommand, RobotAction, Trajectory  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ideal", action="store_true", help="no servo lag / bias")
    ap.add_argument("--no-delay", action="store_true", help="no image delay")
    ap.add_argument("--max-steps", type=int, default=60)
    a = ap.parse_args()
    cfg = SimConfig(max_steps=a.max_steps)
    if a.ideal:
        cfg.ideal_servo()
    if a.no_delay:
        cfg.no_image_delay()
    ad = OmxAdapter(cfg, joint_limits_rad=(np.radians([-270, -120, -120, -100, -270]), np.radians([270, 90, 110, 100, 270])))   # sim frame; elbow reaches 105 deg in S10
    t0 = time.time()
    try:
        obs = ad.reset({"object_xy_m": [0.24, -0.02]}, seed=1)
        print(f"reset done in {time.time() - t0:.0f} s, run dir {ad.run_dir}")
        rs = obs.robot_state
        q0 = rs.joint_positions["primary"].copy()
        print("task:", ad.get_task_context().language, "| delays fl/wr", cfg.fl_img_delay, cfg.wr_img_delay)
        print("joints", np.round(q0, 3), "gripper", round(rs.gripper_positions["primary"], 3))
        for cam, c in obs.cameras.items():
            d = c.depth_m
            print(f"  [{cam}] rgb {c.rgb.shape} depth {np.mean(d > 0) * 100:.0f}% valid, {d[d > 0].min():.3f}-{d.max():.3f} m, cam pos in base {np.round(c.camera_pose.position, 3)}")
        check("observation has both cameras with depth", set(obs.cameras) == {"front-left", "wrist"} and all(np.mean(c.depth_m > 0) > 0.5 for c in obs.cameras.values()))

        # 1) hold still
        hold = RobotAction({"primary": ArmCommand(mode="joint_position", target=q0, gripper_position=None, embodiment="omx")})
        t1 = time.time()
        for _ in range(3):
            r = ad.step(hold)
        k3 = r.diagnostics.get("k"); ok3 = r.ok
        dq = np.max(np.abs(r.observation.robot_state.joint_positions["primary"] - q0))
        print(f"3 hold steps in {time.time() - t1:.1f} s; k={r.diagnostics['k']}; max joint drift {np.degrees(dq):.2f} deg")
        print("  per-joint drift after 3 steps [deg]:", np.round(np.degrees(r.observation.robot_state.joint_positions["primary"] - q0), 2))
        for i in range(12):                                   # keep holding: does it converge, and to what?
            r = ad.step(hold)
            if i in (3, 7, 11):
                print(f"  per-joint drift after {4 + i} steps [deg]:", np.round(np.degrees(r.observation.robot_state.joint_positions["primary"] - q0), 2))
        check("step returns a new frame", ok3 and k3 == 3, f"k={k3}")
        check("holding still keeps the arm within 3 deg (servo bias allowed)", dq < np.radians(3.0), f"{np.degrees(dq):.2f} deg (after 3 steps)")

        okc, dc = ad.success_details()
        check("check_success runs and says False for a bottle on the table", okc is False and dc["inside"] is False and "horizontal_to_bin_m" in dc, f"horiz {dc['horizontal_to_bin_m']:.2f} m, z {dc['z_m']:.3f}")

        # 2) joint1 sweep by +0.2 rad over 1 s, as a Trajectory sampled at 10 Hz (adapter resamples to 15 Hz)
        start = ad.get_robot_state()
        goal = q0.copy(); goal[0] += 0.2
        W = np.linspace(q0, goal, 11)
        traj = Trajectory(joint_positions=W, dt_s=0.1, joint_names=start.joint_names["primary"], planner="smoke", collision_aware=False,
                          expected_start=start, arm="primary", embodiment="omx")
        res = ad.execute_trajectory(traj)
        err = res.final_errors.get("primary", np.nan)
        moved = ad.get_robot_state().joint_positions["primary"][0] - q0[0]
        print(f"trajectory: ok={res.ok} status={res.status} steps={res.steps_executed} final error {np.degrees(err):.2f} deg; joint1 moved {moved:.3f} rad of 0.200")
        check("trajectory executed", res.ok and res.steps_executed >= 15, f"steps={res.steps_executed}")
        check("joint1 followed the sweep to within 0.05 rad", abs(moved - 0.2) < 0.05, f"{moved:.3f}")

        # 3) a stale plan is refused
        bad = Trajectory(joint_positions=W, dt_s=0.1, joint_names=start.joint_names["primary"], planner="smoke", collision_aware=False,
                         expected_start=start, arm="primary", embodiment="omx")
        res2 = ad.execute_trajectory(bad)
        check("a plan from an old start state is refused as stale", (not res2.ok) and str(res2.status.value) == "stale_plan", str(res2.status))

        # 4) gripper
        g0 = ad.get_robot_state().gripper_positions["primary"]
        rc = ad.set_gripper(0.0)
        g1 = ad.get_robot_state().gripper_positions["primary"]
        print(f"gripper {g0:.3f} -> close -> {g1:.3f} ({rc.steps_executed} steps)")
        check("closing the gripper lowers its reading", rc.ok and g1 < g0 - 0.2, f"{g0:.2f}->{g1:.2f}")
        ro = ad.set_gripper(1.0)
        g2 = ad.get_robot_state().gripper_positions["primary"]
        check("opening raises it again", ro.ok and g2 > g1 + 0.2, f"{g1:.2f}->{g2:.2f}")

        # 5) a hard clamp, not a crash, for an out-of-range target
        wild = q0.copy(); wild[1] = 9.0
        rw = ad.step(RobotAction({"primary": ArmCommand(mode="joint_position", target=wild, embodiment="omx")}))
        check("out-of-range joint target is clamped and flagged", rw.ok and rw.diagnostics["clamped"] is True)
        print(f"steps used so far: {ad._steps} of {cfg.max_steps}")
    finally:
        run_dir = ad.run_dir
        ad.close()
    log = run_dir / "phys" / "physics_log.json"
    ok = log.exists()
    check("physics_log.json written after close()", ok, str(log))
    if ok:
        L = json.loads(log.read_text())
        print(f"  log rows {len(L['log'])}; closed_loop {L.get('closed_loop', {}).get('frames')}")
        check("the log holds one row per executed step", abs(len(L["log"]) - ad._steps) <= 1, f"{len(L['log'])} rows vs {ad._steps} steps")
    print("\nFAILED: " + ", ".join(FAILS) if FAILS else "\nALL CHECKS PASSED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
