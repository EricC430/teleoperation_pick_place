#!/usr/bin/env python3
"""Is the bottle inside the front-left image at its nominal placement? (2026-12-06, docs/worklog/2026-12-05_s10_aim28k300_gap.md)

Geometry only: project a standing bottle (cylinder, radius 3.5 cm, height 23 cm = sim/dr_objects_bottle.json bottle_ref) at the
placement's nominal (x, y) (cl_epNN/episode.json cup_xy_m, table z = 0) through the calibrated front-left camera
(10-07 intrinsics with the real lens, 10-14 ArUco extrinsics; same convention as scripts/s10_cup_position.py).
Reports the fraction of sampled body points that land inside the 848x480 image, and the bounding box. Not checked: occlusion
by the arm, and the nominal position is not the real one (the cup fit in s10_cup_position.py found offsets of a few mm to cm).

    python3 scripts/s10_fl_visibility.py <meas dir with cl_epNN/episode.json> [--csv out.csv]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "sim"), str(REPO / "scripts")]
import camera_distortion as cd  # noqa: E402

W, H = 848, 480
R, HT = 0.035, 0.23


def quat_to_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    p = argparse.ArgumentParser(); p.add_argument("meas"); p.add_argument("--csv"); a = p.parse_args()
    M = cd.load_model(REPO / "calibration/2026-10-07_camera_intrinsics_front-left.json"); K = M.K
    X = json.load(open(REPO / "calibration/2026-10-14_camera_extrinsics_front-left.json"))
    T = np.eye(4); T[:3, :3] = quat_to_R(*X["quat_wxyz"]); T[:3, 3] = X["pos_m"]; T[2, 3] -= X.get("table_top_z", 0.0)
    CFW = np.linalg.inv(T)
    az = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    rows = []
    for i in range(36):
        e = json.load(open(Path(a.meas) / f"cl_ep{i:02d}" / "episode.json")); x, y = e["cup_xy_m"]
        P = np.vstack([np.c_[x + R * np.cos(az), y + R * np.sin(az), z * np.ones_like(az)] for z in np.linspace(0, HT, 8)])
        pc = P @ CFW[:3, :3].T + CFW[:3, 3]
        if (pc[:, 2] <= 0.05).any():
            rows.append((i, e["placement"], x, y, 0.0, None)); continue
        ideal = np.c_[K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]]
        uv = cd.distort_pixels(ideal, M)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        rows.append((i, e["placement"], x, y, float(inside.mean()), (float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max()))))
    print("ep  pt    x_m     y_m   inside  bbox(u0 v0 u1 v1)")
    for r in rows:
        bb = "behind camera" if r[5] is None else " ".join(f"{v:6.0f}" for v in r[5])
        print(f"{r[0]:02d} {r[1]:>4} {r[2]:7.3f} {r[3]:7.3f}  {r[4]:5.2f}  {bb}")
    print("fully visible (inside = 1.0):", sum(r[4] == 1.0 for r in rows), "| partly:", sum(0 < r[4] < 1 for r in rows), "| none:", sum(r[4] == 0 for r in rows))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["ep", "placement", "x_m", "y_m", "inside_frac", "bbox"]); [w.writerow(r) for r in rows]


if __name__ == "__main__":
    main()
