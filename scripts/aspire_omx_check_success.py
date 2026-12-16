"""Offline check of aspire_omx/success.py on the S10 closed-loop physics logs (every cl_ep*/*/physics_log.json).
It prints how the provisional rule splits the final object poses and lists the ambiguous ones, to be read by a person.
    uv run --no-project --with numpy python -I scripts/aspire_omx_check_success.py
"""
import glob, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from aspire_omx.success import bin_success, BIN_XY

sys.path.insert(0, str(REPO / "sim")); import scene_constants as S
assert abs(S.BIN_CENTER_X - BIN_XY[0]) < 1e-6 and abs(S.BIN_CENTER_Y - BIN_XY[1]) < 1e-6, "success.BIN_XY drifted from scene_constants"
rows = []
for p in sorted(glob.glob(str(Path.home() / "isaaclab_volume/s10_action_track/meas_bottle/cl_ep*/*/physics_log.json"))):
    R = json.load(open(p))["log"]
    if len(R) < 5 or "cup_pose" not in R[-1]: continue
    ok, d = bin_success([r["cup_pose"] for r in R])
    rows.append((ok, d, p.split("/")[-3] + "/" + p.split("/")[-2]))
n = len(rows); ok = [r for r in rows if r[0]]
print(f"{n} logs, {len(ok)} judged success")
inside_unsettled = [r for r in rows if r[1]["inside"] and not r[1]["settled"]]
print(f"inside the bin but not settled at the last frame: {len(inside_unsettled)}")
z = np.array([r[1]["z_m"] for r in rows]); h = np.array([r[1]["horizontal_to_bin_m"] for r in rows])
print("final z histogram (m):", dict(zip(*[x.tolist() for x in np.histogram(z, bins=[0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.5, 1.0])[::-1][::-1]][::-1])) if False else np.histogram(z, bins=[0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.5, 1.0])[0].tolist(), "bins 0-.05-.10-.15-.25-.35-.5-1")
amb = [r for r in rows if 0.06 < r[1]["horizontal_to_bin_m"] < 0.14 or (r[1]["horizontal_to_bin_m"] <= 0.08 and not (0.10 <= r[1]["z_m"] <= 0.25))]
print(f"ambiguous (horizontal 6-14 cm from the axis, or within 8 cm but z outside the band): {len(amb)}")
for r in amb[:12]: print(f"   {r[2][:52]:52s} horiz {r[1]['horizontal_to_bin_m']:.3f} z {r[1]['z_m']:.3f} settled {r[1]['settled']}")
