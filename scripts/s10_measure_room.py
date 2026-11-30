#!/usr/bin/env python
"""Measure the real room around the arm (back wall, side wall, curtain) from the calibrated front-left camera, for
the S10 real-like sim scene. (2026-12-01, EricC430: put the table, the two walls and the curtain where they really are,
to tell scene layout from render quality.)

Input: a clean front-left background (median of the 36 frame-0 images of the 10/16 closed loop, arm at HOME, cups
removed by the median), the 10-07 intrinsics (RealSense lens model) and the 10-14 extrinsics. World = the table frame
of the extrinsics (table_top_z subtracted: table top z = 0, origin = pan axis on the table, +x ahead, +y left).

Rules (no eyeballing; every detected point is drawn on the overlay):
  table back edge  per column, the first row from the top where (R - B) crosses halfway between the wall and the table
                   (wall and table samples taken from fixed boxes), robust line fit; back-projected onto z = 0
  back wall        the vertical plane through that 3D line  (assumes the table's back edge touches the wall: 推論,
                   a gap of a few cm is invisible from this camera -- check with a tape)
  side wall        the back edge bends where the table meets the second wall: two-segment fit (breakpoint = least
                   residual), the right segment back-projected onto z = 0 gives the second wall's base; corner =
                   intersection of the two base lines (walls assumed vertical)
  curtain          per column, the lowest row of the curtain (grey, darker than the wall above its shadows) and its
                   left/right ends; back-projected onto the back-wall plane (curtain thickness ignored)
The fitted 3D geometry is projected back into the image as a check.

    python scripts/s10_measure_room.py --image outputs/s10_room/fl_median_f0.png --out outputs/s10_room/room.json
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
p.add_argument("--image", required=True)
p.add_argument("--intr", default=str(REPO / "calibration/2026-10-07_camera_intrinsics_front-left.json"))
p.add_argument("--ext", default=str(REPO / "calibration/2026-10-14_camera_extrinsics_front-left.json"))
p.add_argument("--out", required=True)
a = p.parse_args()

img = cv2.imread(a.image); H, W = img.shape[:2]
f = img.astype(np.float32) / 255.0; Rc, Gc, Bc = f[..., 2], f[..., 1], f[..., 0]; L = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
M = cd.load_model(Path(a.intr)); X = json.load(open(a.ext)); q = X["quat_wxyz"]
Rw = Rr.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); O = np.array(X["pos_m"]) - [0, 0, X.get("table_top_z", 0.0)]


def rays(px):   # pixels (N,2) -> unit world directions (N,3)
    ideal = cd.undistort_pixels(np.asarray(px, float), M)
    d = np.c_[(ideal[:, 0] - M.K[0, 2]) / M.K[0, 0], (ideal[:, 1] - M.K[1, 2]) / M.K[1, 1], np.ones(len(ideal))]
    d = d @ Rw.T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def project(P):   # world points (N,3) -> pixels (N,2), with the real lens
    c = (np.asarray(P, float) - O) @ Rw
    ideal = np.c_[c[:, 0] / c[:, 2] * M.K[0, 0] + M.K[0, 2], c[:, 1] / c[:, 2] * M.K[1, 1] + M.K[1, 2]]
    return cd.distort_pixels(ideal, M), c[:, 2] > 0


def robust_line(x, y, it=3, k=2.5):   # y = m x + b, iteratively dropping outliers
    keep = np.ones(len(x), bool)
    for _ in range(it):
        m, b = np.polyfit(x[keep], y[keep], 1); r = y - (m * x + b); s = np.median(np.abs(r[keep])) * 1.4826 + 1e-6
        keep = np.abs(r) < k * s + 1.0
    return m, b, keep


# ---- table back edge: (R - B) crossing between wall and table colours
rb = cv2.GaussianBlur(Rc - Bc, (0, 0), 1.5)
wall_rb = float(np.median(rb[110:150, 40:400])); table_rb = float(np.median(rb[380:470, 40:600])); thr = (wall_rb + table_rb) / 2
cols, rows = [], []
for x in range(4, 800, 4):
    c = rb[120:360, x]; idx = np.flatnonzero((c[:-3] > thr) & (c[1:-2] > thr) & (c[2:-1] > thr))
    if len(idx):
        cols.append(x); rows.append(120 + idx[0])
cols, rows = np.array(cols, float), np.array(rows, float)
# the back edge bends where the table meets the second wall: two image segments, breakpoint = least total residual
best = None
for k_ in range(10, len(cols) - 6):
    r1 = robust_line(cols[:k_], rows[:k_]); r2 = robust_line(cols[k_:], rows[k_:])
    e = sum(np.abs(rows[sl] - (m_ * cols[sl] + b_))[kp].sum() for (m_, b_, kp), sl in ((r1, slice(0, k_)), (r2, slice(k_, None))))
    if best is None or e < best[0]:
        best = (e, k_, r1, r2)
_, kb, (m_e, b_e, keep1), (m_e2, b_e2, keep2) = best
keep_e = np.r_[keep1, keep2]


def wall_from(cs, rs):   # image points of a wall base on the table -> (point, along, normal into room, points, residual mm)
    d = rays(np.c_[cs, rs]); t = -O[2] / d[:, 2]; P = O + t[:, None] * d
    c_ = P[:, :2].mean(0); _, _, vt = np.linalg.svd(P[:, :2] - c_); u_ = np.r_[vt[0], 0.0]
    n_ = np.array([-u_[1], u_[0], 0.0]); p_ = np.r_[c_, 0.0]
    if n_ @ (O - p_) < 0:
        n_ = -n_
    return p_, u_, n_, P, 1000 * np.abs((P - p_) @ n_)


p0, u, n, Pe, resid_mm = wall_from(cols[:kb][keep1], rows[:kb][keep1])          # back wall (left segment)
p1, u1, n1, Pe1, resid1 = wall_from(cols[kb:][keep2], rows[kb:][keep2])         # second wall (right segment)
wall_dist = float(n @ (np.zeros(3) - p0)); wall1_dist = float(n1 @ (np.zeros(3) - p1))
# corner = intersection of the two base lines
A2 = np.c_[u[:2], -u1[:2]]; st_ = np.linalg.solve(A2, (p1 - p0)[:2]); corner_xy = (p0 + st_[0] * u)[:2]
wall_angle = float(np.degrees(np.arccos(abs(u @ u1))))

# ---- curtain: its bottom hem = the first strong vertical brightness step below the fabric (the shadows under the
# pleats start there), per column; ends = the columns where the fabric (dark from the top of the frame) starts / stops
Lb = cv2.GaussianBlur(L, (0, 0), 2.0)
gy = np.abs(cv2.Sobel(Lb, cv2.CV_32F, 0, 1, ksize=5)); wallL = float(np.median(L[110:150, 40:400]))
fabric_col = np.array([np.mean(L[5:40, x] < wallL - 10) > 0.8 for x in range(W)])
cx_, cy_ = [], []
for x in range(380, 780, 3):
    if not fabric_col[x]:
        continue
    g_ = gy[50:135, x]; thr_g = 0.5 * g_.max()
    if g_.max() < 40:
        continue
    cx_.append(x); cy_.append(50 + int(np.flatnonzero(g_ > thr_g)[0]))
cx_, cy_ = np.array(cx_, float), np.array(cy_, float)
Pk = None
if len(cx_):
    dk = rays(np.c_[cx_, cy_]); tk = ((p0 - O) @ n) / (dk @ n); Pk = O + tk[:, None] * dk
    cur_s = (Pk - p0) @ u
    top = rays(np.c_[cx_, np.zeros_like(cx_)]); tt = ((p0 - O) @ n) / (top @ n); Pt = O + tt[:, None] * top
    ends_px = [int(np.flatnonzero(fabric_col)[0]), int(np.flatnonzero(fabric_col)[-1])]

out = {
    "_doc": "scripts/s10_measure_room.py; world = 10-14 front-left extrinsics' table frame (z = table top, origin = pan axis)",
    "image": a.image, "intrinsics": a.intr, "extrinsics": a.ext,
    "table_edge": {"points_used": int(keep_e.sum()), "of": int(len(cols)), "bend_at_px": [float(cols[kb]), float(rows[kb])]},
    "back_wall": {"point_m": p0.tolist(), "along": u.tolist(), "normal_into_room": n.tolist(), "fit_resid_mm_median": float(np.median(resid_mm)),
                  "yaw_deg_vs_world_x": float(np.degrees(np.arctan2(u[1], u[0]))), "arm_origin_distance_m": wall_dist,
                  "measured_along_m": [float(((Pe - p0) @ u).min()), float(((Pe - p0) @ u).max())]},
    "side_wall": {"point_m": p1.tolist(), "along": u1.tolist(), "normal_into_room": n1.tolist(), "fit_resid_mm_median": float(np.median(resid1)),
                  "arm_origin_distance_m": wall1_dist, "points": int(len(Pe1)), "measured_along_m": [float(((Pe1 - p1) @ u1).min()), float(((Pe1 - p1) @ u1).max())]},
    "corner": {"xy_m": corner_xy.tolist(), "angle_between_walls_deg": 180 - wall_angle if wall_angle > 90 else wall_angle},
}
if Pk is not None:
    out["curtain"] = {"columns": int(len(cx_)), "along_wall_m": [float(cur_s.min()), float(cur_s.max())],
                      "bottom_z_m_median": float(np.median(Pk[:, 2])), "fabric_columns_px": ends_px, "bottom_z_m_range": [float(Pk[:, 2].min()), float(Pk[:, 2].max())],
                      "visible_top_z_m_min": float(Pt[:, 2].min()), "ends_xy_m": [(p0 + cur_s.min() * u)[:2].tolist(), (p0 + cur_s.max() * u)[:2].tolist()]}
Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1))

# ---- overlay: detected points (yellow = used, red = rejected) and the fitted 3D geometry projected back (cyan/green/magenta)
ov = img.copy()
for x, y, k in zip(cols, rows, keep_e):
    cv2.circle(ov, (int(x), int(y)), 2, (0, 255, 255) if k else (0, 0, 255), -1)
for x, y in zip(cx_, cy_):
    cv2.circle(ov, (int(x), int(y)), 2, (255, 255, 0), -1)
spans = {0: ((Pe - p0) @ u), 1: ((Pe1 - p1) @ u1)}
for i_, (pp, uu, col) in enumerate(((p0, u, (255, 255, 0)), (p1, u1, (0, 200, 0)))):   # both wall base lines over their measured span
    for zz in (0.0, 0.3):
        P = pp + np.linspace(spans[i_].min() - 0.05, spans[i_].max() + 0.05, 300)[:, None] * uu + [0, 0, zz]
        px, ok = project(P); pts = px[ok & (px[:, 0] > -50) & (px[:, 0] < W + 50) & (px[:, 1] > -50) & (px[:, 1] < H + 50)]
        if len(pts) > 1:
            cv2.polylines(ov, [pts.astype(np.int32)], False, col, 1)
cz = np.linspace(0, 1.0, 100); Pcl = np.c_[np.full(100, corner_xy[0]), np.full(100, corner_xy[1]), cz]
px, ok = project(Pcl); cv2.polylines(ov, [px[ok].astype(np.int32)], False, (0, 0, 255), 1)
if Pk is not None:
    s0, s1 = cur_s.min(), cur_s.max(); zb = float(np.median(Pk[:, 2]))
    rect = np.array([p0 + s0 * u + [0, 0, zb], p0 + s1 * u + [0, 0, zb], p0 + s1 * u + [0, 0, 2.0], p0 + s0 * u + [0, 0, 2.0]])
    px, ok = project(rect); cv2.polylines(ov, [px.astype(np.int32)], True, (255, 0, 255), 1)
cv2.imwrite(str(Path(a.out).with_suffix(".png")), ov); print("overlay", Path(a.out).with_suffix(".png"))
