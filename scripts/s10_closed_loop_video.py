#!/usr/bin/env python
"""S10 closed loop: side-by-side video of what the policy saw in sim vs the real closed loop of the same episode.

Top: real front-left | sim front-left (model input). Bottom: real wrist | sim wrist. Text: frame, cup z, real vs sim
action (lift, elbow, flex, gripper). Real and sim run on the same frame clock from the same start; after the two
trajectories diverge the panels show different motions, not an error. Runs in the lerobot container (decodes the real
dataset).

    python scripts/s10_closed_loop_video.py --dataset-root /s10/real_ds --episode 0 --cl-dir /s10/meas/cl_ep00/cl_te01full --out outputs/s10_closed_loop/ep00.mp4
"""
import argparse, json
from pathlib import Path
import av, cv2, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

p = argparse.ArgumentParser(); p.add_argument("--dataset-root", required=True); p.add_argument("--episode", type=int, required=True)
p.add_argument("--cl-dir", required=True); p.add_argument("--out", required=True); a = p.parse_args()
ds = LeRobotDataset(repo_id=Path(a.dataset_root).name, root=a.dataset_root, episodes=[a.episode])
D = Path(a.cl_dir); L = json.load(open(D / "physics_log.json"))["log"]
n = min(len(ds), len(L)); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out = av.open(a.out, "w"); st = out.add_stream("libx264", rate=15); st.width, st.height = 1696, 1020; st.pix_fmt = "yuv420p"
def u8(t): return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
def pad(img, w): return cv2.copyMakeBorder(img, 0, 0, 0, w - img.shape[1], cv2.BORDER_CONSTANT)
for k in range(n):
    it = ds[k]; r = L[k]
    sf = cv2.cvtColor(cv2.imread(str(D / f"model_in/front-left/frame_{k:05d}.jpg")), cv2.COLOR_BGR2RGB)
    sw = cv2.cvtColor(cv2.imread(str(D / f"model_in/wrist/frame_{k:05d}.jpg")), cv2.COLOR_BGR2RGB)
    top = np.hstack([u8(it["observation.images.front-left"]), sf]); bot = np.hstack([pad(u8(it["observation.images.wrist"]), 848), pad(sw, 848)])
    img = np.vstack([top, bot, np.zeros((60, 1696, 3), np.uint8)])
    ra, sa = it["action"].numpy(), np.array(r["action_pos"])
    txt = f"frame {k}  sim cup z {r['cup_xyz'][2]*100:.1f} cm | action lift/elbow/flex/grip  real {ra[1]:.0f} {ra[2]:.0f} {ra[3]:.0f} {ra[5]:.0f}   sim {sa[1]:.0f} {sa[2]:.0f} {sa[3]:.0f} {sa[5]:.0f}"
    cv2.putText(img, txt, (10, 1000), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for x, lab in ((10, "REAL"), (858, "SIM (policy input)")):
        cv2.putText(img, lab, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    for pk in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
        out.mux(pk)
for pk in st.encode():
    out.mux(pk)
out.close(); print("wrote", a.out, n, "frames")
