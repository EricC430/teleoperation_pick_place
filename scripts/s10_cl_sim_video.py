#!/usr/bin/env python
"""S10 closed loop: sim-only video of one batch, from the frames the policy saw (model_in/), no real recording needed.

Left: sim front-left (848x480) | right: sim wrist (640x480), 15 fps = real time. Text bar: batch tag, episode, placement,
frame, bottle z, gripper action; the outcome (s10_closed_loop_score.classify) is in the bar and the file name.
Runs in the lerobot container (needs av, cv2). (2026-12-09)

    python scripts/s10_cl_sim_video.py --meas /s10/meas_bottle --tag v4k300room_1_tem001 --out outputs/s10_closed_loop/video_v4k300
    (all cl_epNN that have physics_log.json; --eps 0 5 for a subset)
"""
import argparse
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from s10_closed_loop_score import classify  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--meas", required=True); p.add_argument("--tag", required=True); p.add_argument("--out", required=True)
p.add_argument("--eps", type=int, nargs="*")
a = p.parse_args()
M = Path(a.meas); O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
eds = sorted(M.glob("cl_ep*")) if not a.eps else [M / f"cl_ep{e:02d}" for e in a.eps]
W, H, BAR = 848 + 640, 480, 56
for ed in eds:
    D = ed / f"cl_{a.tag}"
    if not (D / "physics_log.json").exists():
        print("skip (no physics_log)", ed.name); continue
    E = json.load(open(ed / "episode.json")); P = json.load(open(D / "physics_log.json")); L = P["log"]
    outcome, zmax = classify(L, E["cup_xy_m"], P.get("bin"))
    F = sorted((D / "model_in/front-left").glob("frame_*.jpg")); Wr = D / "model_in/wrist"
    n = min(len(F), len(L))
    f = O / f"{ed.name}_{E['placement']}_{outcome}.mp4"
    out = av.open(str(f), "w"); st = out.add_stream("libx264", rate=15); st.width, st.height = W, H + BAR; st.pix_fmt = "yuv420p"
    st.options = {"crf": "23"}
    for k in range(n):
        fl = cv2.imread(str(F[k])); wr = cv2.imread(str(Wr / F[k].name))
        img = np.vstack([np.hstack([fl, wr]), np.zeros((BAR, W, 3), np.uint8)])
        r = L[k]; g = r["action_pos"][-1] if r.get("action_pos") else float("nan")
        t1 = f"{a.tag}  {ed.name} ({E['placement']})  ->  {outcome}  (max z {100 * zmax:.1f} cm)"
        t2 = f"frame {k:4d}/{n - 1}   t {k / 15:5.1f} s   bottle z {100 * r['cup_xyz'][2]:5.1f} cm   gripper action {g:6.1f}"
        cv2.putText(img, t1, (10, H + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, t2, (10, H + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        for pk in st.encode(av.VideoFrame.from_ndarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), format="rgb24")):
            out.mux(pk)
    for pk in st.encode():
        out.mux(pk)
    out.close()
    print(f"{f.name}  {n} frames")
