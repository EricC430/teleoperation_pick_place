"""Run one ASPIRE program on the OMX sim, one episode per seed, with ASPIRE's own run artifacts (videos, steps, tool calls).

What `cap-harness run` does, for the OMX adapter (cap-harness' runner has a closed benchmark list; ASPIRE is not modified).
Needs the SAM3 service:  scripts/aspire_omx_sam3_service.sh start
    uv run --no-project --with numpy --with scipy --with requests --with opencv-python-headless --with pillow \
        --with imageio --with imageio-ffmpeg --with trimesh --with python-fcl python -I scripts/aspire_omx_run.py --seeds 0,1,2,3

Each run directory is printed; <out>/summary_<stamp>.json has one row per seed. `held` and `success` come from the sim's
object pose (privileged): they score the run and are never visible to the program.
"""
import argparse, json, os, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))

from aspire_omx.api_factory import build_api, omx_tool_registry
from aspire_omx.backend import SimConfig, sample_object_xy
from aspire_omx.env_adapter import OmxAdapter
from aspire_omx.ik import DEFAULT_LIMITS
from aspire_omx.radial_grasp import RadialGraspProvider
from cap_harness.artifacts import RunRecorder, StepLimitReached, TracedProvider
from cap_harness.providers.sam3.client import Sam3Provider
from cap_harness.runtime import ProgramExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--program", default=str(REPO / "aspire_omx/programs/bottle_to_bin.py"))
ap.add_argument("--seeds", default="0,1,2,3")
ap.add_argument("--max-steps", type=int, default=900)
ap.add_argument("--out", default=str(REPO / "outputs/aspire_omx"))
ap.add_argument("--no-video", action="store_true")
ap.add_argument("--tip-past-axis", type=float, default=0.022, help="RadialGraspProvider: fingertips this far beyond the object axis [m]")
a = ap.parse_args()
program, out = Path(a.program).resolve(), Path(a.out).resolve()
source = program.read_text()
sam = Sam3Provider("http://127.0.0.1:8114", timeout_s=300.0)
assert sam.health(), "SAM3 service not up: scripts/aspire_omx_sam3_service.sh start"


def run(seed: int) -> dict:
    row = {"seed": seed, "tip_past_axis_m": a.tip_past_axis}
    rec = RunRecorder(output_root=out, benchmark="omx_sim", suite="bottle", task_id=0, task_name="bottle_to_bin", seed=seed,
                      max_steps=a.max_steps, camera_width=848, camera_height=480, control_frequency_hz=15.0,
                      capture_videos=not a.no_video, providers={"segmentation": "sam3", "grasping": ("radial",), "ik": ("omx",)})
    row["run_dir"] = str(rec.root)
    adapter = OmxAdapter(SimConfig(max_steps=a.max_steps + 5), joint_limits_rad=DEFAULT_LIMITS, run_observer=rec)
    execution, success, error, reason = None, None, None, "harness_error"
    z0, heights = None, []
    try:
        rec.save_program(program)
        adapter.reset({"object_xy_m": list(sample_object_xy(seed))}, seed=seed)
        z0 = float(adapter.debug_object_pose_world()[2])
        ingest = adapter._ingest

        def ingest_and_track(raw):                         # privileged, scoring only: the object's height every frame
            heights.append(float(raw.cup_pose[2]))
            ingest(raw)
        adapter._ingest = ingest_and_track

        radial = RadialGraspProvider(lambda: adapter.get_observation().cameras["front-left"].camera_pose.position,
                                     tip_past_axis_m=a.tip_past_axis)
        api = build_api(adapter, segmentation_provider=TracedProvider(sam, rec, "sam3"),
                        grasp_providers={"radial": TracedProvider(radial, rec, "radial")}, recorder=rec)
        execution = ProgramExecutor(api.register_tools(omx_tool_registry()), recorder=rec).execute_program(source)
        (rec.root / "logs/program.stdout").write_text(execution.stdout or "")
        success = adapter.check_success()
        reason = "task_succeeded" if success else ("program_completed" if execution.ok else "program_error")
        row["details"] = adapter.success_details()[1]
        if not execution.ok:
            error = execution.error
            row["program_error"] = str(getattr(error, "message", error))
    except StepLimitReached as exc:
        success, reason, error = adapter.check_success(), "step_limit", {"type": "StepLimitReached", "message": str(exc)}
        row["program_error"] = str(exc)
    except Exception as exc:
        row["harness_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["steps"] = adapter._steps
        adapter.close()
    if "harness_error" in row:
        rec.close_incomplete(RuntimeError(row["harness_error"]))
    else:
        rec.finalize(program_ok=bool(execution and execution.ok), task_success=success, termination_reason=reason,
                     program_result=execution, error=error)
    row["success"] = bool(success)
    if z0 is not None and heights:
        # held = stayed >6 cm up for 15 frames (1 s) in a row; a bottle that is knocked over or flicked up does not
        sustained = max((min(heights[i:i + 15]) for i in range(max(1, len(heights) - 14))), default=z0)
        row["rise_cm"] = round((sustained - z0) * 100, 1)
        row["held"] = bool(sustained - z0 > 0.06)
    return row


out.mkdir(parents=True, exist_ok=True)
summary = out / f"summary_{time.strftime('%Y%m%d_%H%M%S')}.json"
rows = []
for s in (int(x) for x in a.seeds.split(",")):
    rows.append(run(s))
    summary.write_text(json.dumps({"program": source, "rows": rows}, indent=1, default=str))
    print(json.dumps(rows[-1], default=str), flush=True)
print(f"\nseeds {len(rows)}: success {sum(r['success'] for r in rows)}, held >=1 s {sum(r.get('held', False) for r in rows)}, "
      f"harness errors {sum('harness_error' in r for r in rows)}\nsummary: {summary}")
