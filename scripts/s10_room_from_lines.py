#!/usr/bin/env python
"""S10: hand-drawn room lines (front-left pixels, outputs/s10_room/user_lines.json from the room-lines tool) -> 3D
walls and curtain in the 10-14 table frame, with consistency checks. (2026-12-01)

  back wall   vertical plane through the table/back-wall line, back-projected onto the table (z = 0)
  corner      vertical line: each drawn corner point is intersected with the back-wall plane; the points should share
              one (x, y) if the corner is on that wall and vertical (spread reported)
  side wall   vertical plane through the corner, along the table edge right of the corner (back-projected onto z = 0)
  curtain     bottom hem points and left/right edges intersected with the back-wall plane (curtain thickness ignored,
              推論: it hangs against the back wall)
    python scripts/s10_room_from_lines.py outputs/s10_room/user_lines.json outputs/s10_room/room_user.json
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rr
REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "sim")]
import camera_distortion as cd  # noqa: E402

J = json.load(open(sys.argv[1])); Ln = J["lines"]
M = cd.load_model(REPO / "calibration/2026-10-07_camera_intrinsics_front-left.json")
X = json.load(open(REPO / "calibration/2026-10-14_camera_extrinsics_front-left.json")); q = X["quat_wxyz"]
Rw = Rr.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); O = np.array(X["pos_m"]) - [0, 0, X["table_top_z"]]


def rays(px):
    i = cd.undistort_pixels(np.asarray(px, float), M)
    d = np.c_[(i[:, 0] - M.K[0, 2]) / M.K[0, 0], (i[:, 1] - M.K[1, 2]) / M.K[1, 1], np.ones(len(i))] @ Rw.T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def on_z0(px):
    d = rays(px); return O + (-O[2] / d[:, 2])[:, None] * d


def on_plane(px, p, n):
    d = rays(px); return O + (((p - O) @ n) / (d @ n))[:, None] * d


def dense(pts, step=4.0):   # sample a drawn polyline every `step` px
    pts = np.asarray(pts, float); out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(np.linalg.norm(b - a) / step)); out += [a + (b - a) * t for t in np.linspace(0, 1, k + 1)[1:]]
    return np.array(out)


def vplane(P):   # vertical plane through ground points P: point, along, normal (towards the camera)
    c = P[:, :2].mean(0); _, _, vt = np.linalg.svd(P[:, :2] - c); u = np.r_[vt[0], 0.0]; n = np.array([-u[1], u[0], 0.0]); p = np.r_[c, 0.0]
    if n @ (O - p) < 0:
        n = -n
    return p, u, n


Pb = on_z0(dense(Ln["table_back_wall"]["points_px"])); pb, ub, nb = vplane(Pb)
drawn_wall = (pb, ub, nb)
if len(sys.argv) > 3:   # back wall from the automatic edge detection instead (scripts/s10_measure_room.py: follows the curved
    # image edge, 190 points; a 2-point line drawn on the distorted image is not the straight 3D edge)
    A_ = json.load(open(sys.argv[3]))["back_wall"]; pb, ub, nb = (np.array(A_[k]) for k in ("point_m", "along", "normal_into_room"))
    Pb = Pb  # drawn points kept only for the comparison below
corner_px = np.array(Ln["corner"]["points_px"], float)
Pc = on_plane(corner_px, pb, nb)
cxy = Pc[:, :2].mean(0)
# side wall: the table edge right of the corner pixel
tr = dense(Ln["table_right"]["points_px"]); right = tr[tr[:, 0] >= corner_px[:, 0].min()]
Pr = on_z0(right); ps, us, ns = vplane(Pr)
cs_dist = float(abs((np.r_[cxy, 0] - ps) @ ns))                       # corner vs side-wall line
ang = float(np.degrees(np.arccos(abs(ub @ us))))
# the segment between the bend and the corner
mid = tr[tr[:, 0] < corner_px[:, 0].min()]; Pm = on_z0(mid) if len(mid) else np.zeros((0, 3))
cb = on_plane(Ln["curtain_bottom"]["points_px"], pb, nb); cl = on_plane(Ln["curtain_left"]["points_px"], pb, nb); cr = on_plane(Ln["curtain_right"]["points_px"], pb, nb)
s = lambda P: (P - pb) @ ub   # noqa: E731  position along the back wall
out = {
    "_doc": "scripts/s10_room_from_lines.py; table frame of the 10-14 front-left extrinsics (z = table top, origin = pan axis, +x ahead, +y left)",
    "source": sys.argv[1],
    "back_wall": {"point_m": pb.tolist(), "along": ub.tolist(), "normal_into_room": nb.tolist(),
                  "distance_from_pan_axis_m": float(nb @ (np.zeros(3) - pb)), "yaw_deg": float(np.degrees(np.arctan2(ub[1], ub[0]))),
                  "drawn_points_off_plane_mm_max": float(1000 * np.abs((Pb - pb) @ nb).max()),
                  "source": "auto edge detection " + sys.argv[3] if len(sys.argv) > 3 else "drawn line",
                  "drawn_line_vs_used_deg": float(np.degrees(np.arccos(min(1.0, abs(drawn_wall[1] @ ub)))))},
    "corner": {"xy_m": cxy.tolist(), "drawn_points_z_m": Pc[:, 2].tolist(), "drawn_points_xy_spread_mm": float(1000 * np.linalg.norm(Pc[:, :2] - cxy, axis=1).max()),
               "along_back_wall_m": float(s(np.r_[cxy, 0][None])[0])},
    "side_wall": {"point_m": ps.tolist(), "along": us.tolist(), "normal_into_room": ns.tolist(), "angle_to_back_wall_deg": ang,
                  "corner_off_side_wall_line_mm": 1000 * cs_dist, "distance_from_pan_axis_m": float(ns @ (np.zeros(3) - ps))},
    "bend_to_corner_edge": {"points_xy_m": Pm[:, :2].tolist()[::4], "distance_to_back_wall_m": (np.abs((Pm - pb) @ nb)).tolist()[::4] if len(Pm) else []},
    "curtain_on_back_wall": {"bottom_z_m": cb[:, 2].tolist(), "bottom_z_median_m": float(np.median(cb[:, 2])),
                             "left_along_m": s(cl).tolist(), "right_along_m": s(cr).tolist(), "left_z_m": cl[:, 2].tolist(), "right_z_m": cr[:, 2].tolist(),
                             "left_xy_m": cl[0, :2].tolist(), "right_xy_m": cr[0, :2].tolist(), "visible_top_z_m": float(max(cl[:, 2].max(), cr[:, 2].max()))},
}
json.dump(out, open(sys.argv[2], "w"), indent=1)
r = lambda v: np.round(v, 3).tolist()   # noqa: E731
print("back wall (%s): %.3f m ahead of the pan axis, yaw %.1f deg; drawn line off this plane max %.1f mm, %.1f deg" % (out["back_wall"]["source"], out["back_wall"]["distance_from_pan_axis_m"], out["back_wall"]["yaw_deg"], out["back_wall"]["drawn_points_off_plane_mm_max"], out["back_wall"]["drawn_line_vs_used_deg"]))
print("corner: xy", r(cxy), "drawn points at z", r(Pc[:, 2]), "-> xy spread %.1f mm (0 = vertical and on the back wall)" % out["corner"]["drawn_points_xy_spread_mm"])
print("side wall: angle to back wall %.1f deg, corner off its line %.1f mm, %.3f m from pan axis" % (ang, 1000 * cs_dist, out["side_wall"]["distance_from_pan_axis_m"]))
print("bend->corner edge distance to back wall (m):", r(out["bend_to_corner_edge"]["distance_to_back_wall_m"]))
print("curtain: bottom z median %.3f (range %.3f..%.3f), left along %s at z %s, right along %s at z %s, corner along %.3f" % (
    out["curtain_on_back_wall"]["bottom_z_median_m"], cb[:, 2].min(), cb[:, 2].max(), r(s(cl)), r(cl[:, 2]), r(s(cr)), r(cr[:, 2]), out["corner"]["along_back_wall_m"]))
