"""Control experiment: the same motion program and grasp rules, but the bottle pose is read from the simulator (PRIVILEGED).

No camera, no SAM3, no LLM. The true bottle becomes an ideal cylinder point cloud, which goes through the SAME RadialGraspProvider
(pitch/height variants, IK, self-collision), and the resulting grasp is written into bottle_to_bin.py in place of its perception block.
So (this score) - (bottle_to_bin score) on the same seeds = what perception costs. It is a script run by the host, not a CaP program.

    uv run --no-project --with numpy --with scipy --with requests --with opencv-python-headless --with pillow --with imageio \
      --with imageio-ffmpeg --with trimesh --with python-fcl python -I aspire_omx/programs/oracle_ik.py --seeds 220,221
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))

from aspire_omx.api_factory import build_api, omx_tool_registry
from aspire_omx.backend import SimConfig, sample_object_xy
from aspire_omx.env_adapter import OmxAdapter
from aspire_omx.ik import DEFAULT_LIMITS
from aspire_omx.radial_grasp import RadialGraspProvider
from cap_harness.artifacts import RunRecorder, StepLimitReached
from cap_harness.contracts import PointCloud
from cap_harness.runtime import ProgramExecutor

HEIGHT_M, DIAMETER_M = 0.23, 0.065      # bottle_ref

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", required=True)
ap.add_argument("--out", default=str(REPO / "outputs/aspire_oracle"))
ap.add_argument("--max-steps", type=int, default=900)
ap.add_argument("--no-video", action="store_true")
a = ap.parse_args()
out = Path(a.out).resolve()
source = (REPO / "aspire_omx/programs/bottle_to_bin.py").read_text()
head = source[:source.index('seg = segment_text(')]
tail = source[source.index('quat = g.pose.quaternion_wxyz'):]
# the grasp becomes literals: programs may only `import math` and cannot build objects
SWAP = [("g.pose.quaternion_wxyz", "GRASP_Q"), ('g.metadata["pre_grasp_offset_m"]', "GRASP_PRE"), ("g.pose.position", "GRASP_P"),
        ('g.metadata["approach"]', "GRASP_APPROACH"), ('g.metadata["pitch_deg"]', "GRASP_PITCH"), ("g.width_m", "GRASP_WIDTH")]
for old, new in SWAP:
    tail = tail.replace(old, new)
assert "g." not in tail.replace("logging.", ""), "bottle_to_bin.py uses a grasp field this script does not inject"


def true_cylinder(adapter) -> np.ndarray:
    """Surface points [robot_base] of the bottle where the simulator says it is (origin of the asset = bottom centre)."""
    T_bo = adapter._builder.object_pose_base(adapter._raw.cup_pose, adapter._raw.link_poses_now)
    z, th = np.meshgrid(np.linspace(0, HEIGHT_M, 90), np.linspace(0, 2 * np.pi, 90, endpoint=False))
    local = np.stack([DIAMETER_M / 2 * np.cos(th), DIAMETER_M / 2 * np.sin(th), z, np.ones_like(z)], axis=-1).reshape(-1, 4)
    return (local @ T_bo.T)[:, :3]


def run(seed: int) -> dict:
    row = {"seed": seed}
    rec = RunRecorder(output_root=out, benchmark="omx_sim", suite="oracle", task_id=0, task_name="oracle_ik", seed=seed,
                      max_steps=a.max_steps, camera_width=848, camera_height=480, control_frequency_hz=15.0,
                      capture_videos=not a.no_video, providers={"object_pose": "simulator", "ik": ("omx",)})
    row["run_dir"] = str(rec.root)
    adapter = OmxAdapter(SimConfig(max_steps=a.max_steps + 5), joint_limits_rad=DEFAULT_LIMITS, run_observer=rec)
    execution, success, error, reason = None, None, None, "harness_error"
    try:
        adapter.reset({"object_xy_m": list(sample_object_xy(seed))}, seed=seed)
        cloud = PointCloud(points=true_cylinder(adapter), frame="robot_base")
        camera = adapter.get_observation().cameras["front-left"].camera_pose.position
        row["cloud_min"], row["cloud_max"] = cloud.points.min(0).round(3).tolist(), cloud.points.max(0).round(3).tolist()
        grasps = RadialGraspProvider(lambda: camera).generate_grasps(cloud, max_candidates=1)
        if not grasps.ok:
            raise ValueError("no grasp: " + grasps.error.message)
        g = grasps.grasps[0]
        values = {"GRASP_P": [float(v) for v in g.pose.position], "GRASP_Q": [float(v) for v in g.pose.quaternion_wxyz],
                  "GRASP_PRE": [float(v) for v in g.metadata["pre_grasp_offset_m"]], "GRASP_APPROACH": str(g.metadata["approach"]),
                  "GRASP_PITCH": float(g.metadata["pitch_deg"]), "GRASP_WIDTH": float(g.width_m)}
        program = head + "".join(f"{k} = {v!r}\n" for k, v in values.items()) + tail
        path = rec.root / "oracle_program.py"; path.write_text(program); rec.save_program(path)
        api = build_api(adapter, recorder=rec)
        execution = ProgramExecutor(api.register_tools(omx_tool_registry()), recorder=rec).execute_program(program)
        (rec.root / "logs/program.stdout").write_text(execution.stdout or "")
        success = adapter.check_success()
        reason = "task_succeeded" if success else ("program_completed" if execution.ok else "program_error")
        row.update(approach=g.metadata["approach"], pitch_deg=g.metadata["pitch_deg"], details=adapter.success_details()[1])
        if not execution.ok:
            error = execution.error
            row["program_error"] = str(getattr(error, "message", error))
    except StepLimitReached as exc:
        success, reason, error = adapter.check_success(), "step_limit", {"type": "StepLimitReached", "message": str(exc)}
        row["program_error"] = str(exc)
    except ValueError as exc:                                   # no candidate: a result of this control, not a crash
        success, reason, row["program_error"] = False, "program_error", str(exc)
    except Exception as exc:
        row["harness_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["steps"] = adapter._steps
        adapter.close()
    if "harness_error" in row or execution is None:
        rec.close_incomplete(RuntimeError(row.get("harness_error") or row.get("program_error", "not run")))
    else:
        rec.finalize(program_ok=bool(execution.ok), task_success=success, termination_reason=reason, program_result=execution, error=error)
    row["success"] = bool(success)
    return row


out.mkdir(parents=True, exist_ok=True)
summary = out / f"summary_{time.strftime('%Y%m%d_%H%M%S')}.json"
rows = []
for s in (int(x) for x in a.seeds.split(",")):
    rows.append(run(s))
    summary.write_text(json.dumps({"rows": rows}, indent=1, default=str))
    print(json.dumps(rows[-1], default=str), flush=True)
print(f"\nseeds {len(rows)}: success {sum(r['success'] for r in rows)}, harness errors {sum('harness_error' in r for r in rows)}\nsummary: {summary}")
