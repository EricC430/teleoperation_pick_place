#!/usr/bin/env python3
"""S10 §5 (2nd version): real-vs-sim overlay, sim side from instance segmentation (dr_render.py save_masks=1), not from colour.

Per frame and camera (full resolution 848x480):
  * edge fit  : contour of the sim mask (arm = label 1, cup = label 2) -> distance to the nearest REAL image edge (Canny on the
                blurred grey frame, same edges as s10_cup_position.py). Reported: median distance and the share of contour points
                within 3 px. Scene edges next to the arm (table edge, chair) can only make this look better, never worse.
  * arm IoU   : real dark pixels (V < 60, regions dark in > 80% of frames (chair, bin stand) removed, dilated 9 px) vs sim arm mask. The real arm is black, the real side
                needs no segmentation. The real dark mask contains the arm's shadow-free silhouette plus cables; IoU is a lower bound.
Frames are used when the sim mask has >= MIN_PX pixels (arm: 3000, cup: 800). Sim frame k is compared with real frame k (the render
already applies render_lag_frames of the dr config). Run inside the isaac-lab container (numpy/cv2/scipy there, pyarrow in pylibs):

    PYTHONPATH=/workspace/test_isaaclab/pylibs:<scripts dir> python3 s10_overlay_mask_score.py <dataset dir> <render dir pattern with {ep}> <cam> <out json> <ep> [<ep> ...]
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import compose_replay_ext_video as C

ds = Path(sys.argv[1]); pat = sys.argv[2]; cam = sys.argv[3]; outj = sys.argv[4]; eps = [int(x) for x in sys.argv[5:]]
C.CAM = cam; V_MAX = 60; MIN_PX = {1: 3000, 2: 800}; NEAR_PX = 3.0
K3 = np.ones((3, 3), np.uint8)


def contour_pts(m):
    g = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, K3) > 0
    return np.argwhere(g)   # (y, x)


res = {}
for ep in eps:
    real = list(C.real_frames(ds, ep)); d = Path(pat.format(ep=f"{ep:02d}"))
    mdir = d / f"{cam}_mask"; n = len(real)
    dark = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 2] < V_MAX for f in real])
    static = cv2.dilate((dark.mean(0) > 0.8).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    rec = {1: [], 2: []}; ious = []
    for k in range(n):
        mp = mdir / f"frame_{k:05d}.png"
        if not mp.exists():
            continue
        lab = cv2.imread(str(mp), 0)
        if lab is None:
            continue
        if lab.shape != real[k].shape[:2]:
            lab = cv2.resize(lab, (real[k].shape[1], real[k].shape[0]), interpolation=cv2.INTER_NEAREST)
        g = cv2.GaussianBlur(cv2.cvtColor(real[k], cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
        dt = cv2.distanceTransform(255 - cv2.Canny(g, 30, 90), cv2.DIST_L2, 3)
        for L in (1, 2):
            m = lab == L
            if m.sum() < MIN_PX[L]:
                continue
            p = contour_pts(m); H_, W_ = m.shape; p = p[(p[:, 0] > 3) & (p[:, 0] < H_ - 4) & (p[:, 1] > 3) & (p[:, 1] < W_ - 4)]   # the image border is not an edge of the object
            if len(p) < 50:
                continue
            dd = dt[p[:, 0], p[:, 1]]
            rec[L].append((k, float(np.median(dd)), float((dd <= NEAR_PX).mean())))
            if L == 1:
                a = dark[k] & ~static; b = m & ~static
                ious.append((k, float((a & b).sum() / max((a | b).sum(), 1))))
    out = {"frames": n}
    for L, nm in ((1, "arm"), (2, "cup")):
        r = np.array(rec[L]) if rec[L] else np.zeros((0, 3))
        out[nm] = {"n": int(len(r)), "med_dist_px": float(np.median(r[:, 1])) if len(r) else None, "p90_dist_px": float(np.percentile(r[:, 1], 90)) if len(r) else None,
                   "frac_within_3px": float(r[:, 2].mean()) if len(r) else None, "frames": r[:, 0].astype(int).tolist(), "per_frame_med_px": r[:, 1].tolist(), "per_frame_within3": r[:, 2].tolist()}
    out["arm_iou_median"] = float(np.median([v for _, v in ious])) if ious else None
    out["arm_iou_p10"] = float(np.percentile([v for _, v in ious], 10)) if ious else None
    res[ep] = out
    a, c = out["arm"], out["cup"]
    f = lambda x, s="%.1f": (s % x) if x is not None else "-"
    print(f"ep{ep:02d} {cam}: arm n={a['n']} dist med {f(a['med_dist_px'])} p90 {f(a['p90_dist_px'])} px, within3px {f(a['frac_within_3px'], '%.2f')}, IoU med {f(out['arm_iou_median'], '%.2f')} (p10 {f(out['arm_iou_p10'], '%.2f')})"
          f" | cup n={c['n']} dist med {f(c['med_dist_px'])} p90 {f(c['p90_dist_px'])} px, within3px {f(c['frac_within_3px'], '%.2f')}", flush=True)
json.dump(res, open(outj, "w"))
