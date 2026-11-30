#!/usr/bin/env python
"""S10: a wood texture for the sim table, cut from the real front-left background. (2026-12-01, EricC430: take the
left part of the image, where the arm casts no shadow)

1. Region: the largest square of the table plane (axes = the table's own: along the back wall and into the room, the
   same axes dr_render.py build_room gives the table box) whose every point projects into the allowed image area:
   left of --max-x px, at least --edge-margin px below the table's back edge, above the bottom of the frame.
2. Rectify: sample the median background at the projected point of each texel (real lens, bilinear).
3. Flat-field: divide out the large-scale brightness (Gaussian, sigma = tile / 6) so only the grain remains, then
   restore the region's mean colour (sRGB, = what the camera saw; the lighting of the room is not removed).
4. Mirror 2 x 2 so the texture repeats without seams; tile size in metres goes to the scene file.
Texel (c, r) of the output = table point  base + (c / W) * T * along + (1 - r / H) * T * across  (USD st: t up).

    python scripts/s10_table_texture.py --scene sim/dr_scene_s10_real_like_room.json --image outputs/s10_room/fl_median_f0.png \
        --out outputs/s10_room/table_wood.png
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rr

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "sim")]
import camera_distortion as cd  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", required=True); p.add_argument("--image", required=True); p.add_argument("--out", required=True)
p.add_argument("--max-x", type=float, default=440); p.add_argument("--edge-margin", type=float, default=12)
p.add_argument("--res", type=int, default=512)
a = p.parse_args()
R = json.load(open(a.scene))["room"]
img = cv2.imread(a.image).astype(np.float32); H, W = img.shape[:2]
M = cd.load_model(REPO / "calibration/2026-10-07_camera_intrinsics_front-left.json")
X = json.load(open(REPO / "calibration/2026-10-14_camera_extrinsics_front-left.json")); q = X["quat_wxyz"]
Rw = Rr.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); O = np.array(X["pos_m"]) - [0, 0, X["table_top_z"]]


def project(P):
    c = (P - O) @ Rw
    ideal = np.c_[c[:, 0] / c[:, 2] * M.K[0, 0] + M.K[0, 2], c[:, 1] / c[:, 2] * M.K[1, 1] + M.K[1, 2]]
    return cd.distort_pixels(ideal, M), c[:, 2] > 0


# table axes exactly as dr_render.py build_room
nb = np.r_[np.asarray(R["back_wall"]["normal"], float), 0.0]; nb /= np.linalg.norm(nb)
pb = np.r_[np.asarray(R["back_wall"]["point"], float), 0.0]
corner = np.r_[np.asarray(R["side_wall"]["corner"], float), 0.0]
away = np.array([-nb[1], nb[0], 0.0])
if (pb - corner) @ away < 0:
    away = -away
yaw = np.arctan2(away[1], away[0]); across = np.array([-np.sin(yaw), np.cos(yaw), 0.0])   # box local +y
# allowed image area: left of max_x, below the back edge (its projection) + margin, inside the frame
edge = pb + np.linspace(-3, 3, 2000)[:, None] * away
ep_, ok = project(edge); ep_ = ep_[ok]; ep_ = ep_[np.argsort(ep_[:, 0])]


def allowed(px):
    yb = np.interp(px[:, 0], ep_[:, 0], ep_[:, 1])
    return (px[:, 0] > 2) & (px[:, 0] < a.max_x) & (px[:, 1] > yb + a.edge_margin) & (px[:, 1] < H - 3)


# search the largest allowed square: origin (s along, t across from pb), side T
best = None
for T in np.arange(0.60, 0.10, -0.02):
    for s0 in np.arange(-0.5, 1.5, 0.02):
        for t0 in np.arange(0.0, 1.0, 0.02):   # into the room from the wall: across or -across, try both signs below
            for sg in (1, -1):
                g = np.linspace(0, T, 9)
                P = pb + (s0 + g[:, None, None]) * away + sg * (t0 + g[None, :, None]) * across
                px, okp = project(P.reshape(-1, 3))
                if okp.all() and allowed(px).all() and ((P.reshape(-1, 3) - pb) @ nb >= 0).all():
                    best = (T, s0, t0, sg); break
            if best: break
        if best: break
    if best: break
assert best, "no allowed square found"
T, s0, t0, sg = best
n = a.res; cc, rr = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
u = cc / n * T; v = (1 - rr / n) * T
base = pb + s0 * away + (t0 * sg) * across
P = base + u[..., None] * away + (sg * v)[..., None] * across
px, _ = project(P.reshape(-1, 3)); mx = px[:, 0].reshape(n, n).astype(np.float32); my = px[:, 1].reshape(n, n).astype(np.float32)
tex = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
mean = tex.reshape(-1, 3).mean(0)
low = cv2.GaussianBlur(tex, (0, 0), n / 6)
flat = np.clip(tex / np.maximum(low, 1) * mean, 0, 255)
tile = np.vstack([np.hstack([flat, flat[:, ::-1]]), np.hstack([flat[::-1], flat[::-1, ::-1]])])
Path(a.out).parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(a.out, tile.astype(np.uint8))
# check image: the sampled square outlined on the background
ov = img.copy().astype(np.uint8)
quad = np.array([base, base + T * away, base + T * away + sg * T * across, base + sg * T * across])
qp, _ = project(quad); cv2.polylines(ov, [qp.astype(np.int32)], True, (0, 255, 255), 2)
cv2.imwrite(str(Path(a.out).with_name(Path(a.out).stem + "_region.png")), ov)
info = {"tile_m": float(2 * T), "square_m": float(T), "sign_across": int(sg), "mean_bgr": mean.round(1).tolist(),
        "texel_mm": float(1000 * T / n), "region_px_bbox": [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]}
json.dump(info, open(str(Path(a.out).with_suffix(".json")), "w"), indent=1); print(json.dumps(info))
