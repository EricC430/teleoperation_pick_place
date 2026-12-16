"""PROVISIONAL success rule for the bottle -> bin task (2026-12-10; to be replaced by the real-robot definition).

docs/experiment_spec.md §1-1: success = pick up -> move to the target zone -> release -> the object ends INSIDE the bin.
Provisional rule on the object's world pose (privileged: the sim's, never shown to a generated program):
  - its origin is within `radius_m` (horizontally) of the bin axis,
  - its origin is between `z_lo` and `z_hi` (resting inside the bin; in S10 logs a bottle resting in the bin has z ~0.13 and one
    still held above it ~0.41, one on the table ~0.034),
  - it is settled: the origin moved less than `settle_m` over the last `settle_frames` frames (so a falling/held bottle is not success).
Not checked (not needed for this rule): that the gripper released it, how it got there. Thresholds are guesses fitted to the
distribution in the S10 logs (see scripts/aspire_omx_check_success.py), not to the real evaluation. [未確認]
"""
from __future__ import annotations

import numpy as np

# sim/scene_constants.py: BIN_CENTER_X/Y, BIN_OPENING_DIA/2 = 0.10, BIN_BASE_Z = 0.11, BIN_HEIGHT = 0.22 (world frame)
BIN_XY = (-0.02875, -0.275)


def bin_success(cup_pose_history, *, bin_xy=BIN_XY, radius_m: float = 0.08, z_lo: float = 0.10, z_hi: float = 0.25,
                settle_frames: int = 3, settle_m: float = 0.005) -> tuple[bool, dict]:
    """cup_pose_history: list of [x y z qw qx qy qz] (world), oldest first, newest last."""
    h = np.asarray(cup_pose_history, float)
    if len(h) < settle_frames:
        return False, {"reason": "not enough history", "frames": int(len(h))}
    p = h[-1, :3]
    horiz = float(np.hypot(p[0] - bin_xy[0], p[1] - bin_xy[1]))
    moved = float(np.max(np.linalg.norm(h[-settle_frames:, :3] - p, axis=1)))
    inside = horiz <= radius_m and z_lo <= p[2] <= z_hi
    settled = moved <= settle_m
    return bool(inside and settled), {"horizontal_to_bin_m": horiz, "z_m": float(p[2]), "moved_last_frames_m": moved, "inside": bool(inside), "settled": bool(settled)}
