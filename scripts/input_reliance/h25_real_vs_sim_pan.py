#!/usr/bin/env python
"""h25 (2026-12-09): does v4 aim off only on SIM-look images? Offline, same frames, two looks.

Hypothesis (推論, 12-09): v4's sim renders all come from shifted front-left poses (mean +11 cm y, +9 cm z, optical
axis ~-15 deg azimuth vs calibrated), its real demos all from the calibrated pose, so "sim look" may stand for
"shifted camera" -> in a sim scene with the calibrated camera v4 aims off (+10 deg pan at first close in S10).
r164s96's sim was rendered at the calibrated pose, so it has no such link.

Frames, both driven by the SAME third model (aimfix28_twoobj10 300k), same v4 placement list, neither in the training
set of v4 or r164s96:
  real  rollout_omx_aimfix28_twoobj10_300k_..._20261118_141713 (dorm, calibrated front-left)
  sim   S10 cl_aim28k300room_1_tem001 (room + wood scene, calibrated front-left, model_in/ jpgs + state_pos)
Per episode: frames 0 .. first close (gripper action above 80 then below 70), every --stride frames.
Per frame: pan of the newest chunk (predict_action_chunk, first --k steps averaged) for each model, and the pan of
the action the driving model actually executed (reference only). Units -> deg with 0.0314 rad/unit.
Output: per-frame CSV, and median signed v4 - r164s96 pan (deg) on real vs on sim.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

FL, WR = "observation.images.front-left", "observation.images.wrist"
DEG = math.degrees(0.03141593)


def first_close(g):
    opened = False
    for k, v in enumerate(g):
        if v > 80: opened = True
        if opened and v < 70: return k
    return None


def load(ck):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    ck = Path(ck); cfg = PreTrainedConfig.from_pretrained(str(ck))
    pol = get_policy_class(json.load(open(ck / "config.json"))["type"]).from_pretrained(str(ck), config=cfg).eval().to("cuda")
    pre, post = make_pre_post_processors(pol.config, pretrained_path=str(ck))
    return pol, pre, post


def pan(m, state, fl, wr, k):
    pol, pre, post = m
    obs = {"observation.state": torch.as_tensor(state, dtype=torch.float32).reshape(1, -1), FL: fl, WR: wr, "task": [""]}
    with torch.no_grad():
        c = pol.predict_action_chunk(pre(obs))[0, :k]
    return float(np.mean([post(c[i:i + 1])[0, 0].item() for i in range(c.shape[0])]))


def jpg(p):
    return torch.from_numpy(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)).float().div(255).permute(2, 0, 1).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--real-root", required=True); ap.add_argument("--meas", required=True); ap.add_argument("--sim-tag", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--stride", type=int, default=10); ap.add_argument("--k", type=int, default=15)
    a = ap.parse_args()
    M = {"v4": load(a.v4), "ref": load(a.ref)}
    rows = []
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = Path(a.real_root)
    for ep in range(36):
        ds = LeRobotDataset(repo_id=root.name, root=str(root), episodes=[ep])
        g = [float(ds.hf_dataset[i]["action"][5]) for i in range(len(ds))]
        kc = first_close(g)
        if kc is None: continue
        for f in range(0, kc + 1, a.stride):
            it = ds[f]
            fl, wr = it[FL].unsqueeze(0), it[WR].unsqueeze(0)
            r = {"look": "real", "ep": ep, "frame": f, "to_close": kc - f, "exec_pan": float(it["action"][0])}
            for n, m in M.items(): r[n] = pan(m, it["observation.state"], fl, wr, a.k)
            rows.append(r)
        print("real ep", ep, "close", kc, flush=True)
    for ep in range(36):
        D = Path(a.meas) / f"cl_ep{ep:02d}" / f"cl_{a.sim_tag}"
        L = json.load(open(D / "physics_log.json"))["log"]
        kc = first_close([r["action_pos"][-1] for r in L])
        if kc is None: continue
        for f in range(0, kc + 1, a.stride):
            fl, wr = jpg(D / f"model_in/front-left/frame_{f:05d}.jpg"), jpg(D / f"model_in/wrist/frame_{f:05d}.jpg")
            r = {"look": "sim", "ep": ep, "frame": f, "to_close": kc - f, "exec_pan": L[f]["action_pos"][0]}
            for n, m in M.items(): r[n] = pan(m, L[f]["state_pos"], fl, wr, a.k)
            rows.append(r)
        print("sim ep", ep, "close", kc, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for look in ("real", "sim"):
        R = [r for r in rows if r["look"] == look]
        d = np.array([r["v4"] - r["ref"] for r in R]) * DEG
        dv = np.array([r["v4"] - r["exec_pan"] for r in R]) * DEG; dr = np.array([r["ref"] - r["exec_pan"] for r in R]) * DEG
        print(f"{look}: n {len(R)} frames  v4 - r164s96 pan: median {np.median(d):+.2f} deg, mean {d.mean():+.2f}, "
              f"frac > 0 {np.mean(d > 0):.2f} | vs executed: v4 {np.median(dv):+.2f}, r164s96 {np.median(dr):+.2f} deg")


if __name__ == "__main__":
    main()
