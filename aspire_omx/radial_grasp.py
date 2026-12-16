"""A grasp backend that only proposes grasps the 5-DOF OMX can make (ASPIRE `GraspProvider`, backend name "radial").

Why: Contact-GraspNet samples 6-DOF grasps and only ~9 % of its candidates were within 10 deg of a pose this arm can reach
(docs/worklog/2026-12-10_aspire_omx_pipeline.md section 4). This backend inverts the problem: the approach is fixed to the radial
vertical plane through the pan axis, at a low pitch, and only the object's position and size come from the point cloud.
The fingertips go `tip_past_axis_m` beyond the object's axis.

Unlike Contact-GraspNet's, a candidate's pose IS the end_effector_link pose (fingertip centre): a program can pass it straight to
move_to_pose. The pre-grasp is the grasp position plus metadata["pre_grasp_offset_m"] (robot_base):
  "along": back along the tool x axis (the normal case);
  "above": straight up, jaws open, then down around the object. Used only when no "along" grasp is reachable: closer than ~22 cm to the
           pan axis there is no forward-facing solution 8 cm (or even 5 cm) back, and the wrist has to point level or down.
A candidate is dropped if the arm would run into itself anywhere along pre-grasp -> grasp -> lift (selfcollision.py).

Assumptions (the object, as seen by ONE camera):
  - upright and roughly round in plan view: its width across the line of sight is also its depth, so the axis is half a width
    behind the nearest visible surface. A flat or elongated lying object breaks this.
  - narrow enough for the jaws (`max_width_m`).
Height, pitch and depth defaults = the median grasp of 149 sustained lifts of this bottle by trained policies in the sim (S10 closed-loop
logs): 17.6 cm above the bottom of a 23 cm bottle, tool pitched 9 deg UP, tips 2.2 cm past the axis. Grasping above the centre of mass
lets the object hang; at mid height it swung in the jaws and slipped out. [未確認] for other objects.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .embodiment import BASE_FRAME
from .ik import FORWARD_LIMITS, OmxIK, fk
from .selfcollision import SelfCollision

# (pitch DOWN [deg], negative = the tool points slightly up; height offset from the nominal grasp height [m]), best first
VARIANTS = ((-10, 0.0), (-5, 0.0), (-15, 0.0), (-10, -0.015), (-10, 0.015), (0, 0.0), (-20, 0.0), (-5, -0.015), (0, -0.03))
# tried only if none of the above works from behind
ABOVE_VARIANTS = ((-10, 0.0), (0, 0.0), (10, 0.0), (20, 0.0), (10, -0.015), (20, -0.015), (30, 0.0))


class RadialGraspProvider:
    def __init__(self, camera_position, *, ik: OmxIK | None = None, height_fraction: float = 0.75, height_range_m=(0.02, 0.19),
                 retreat_m: float = 0.08, above_m: float = 0.09, lift_m: float = 0.08, max_width_m: float = 0.085, tip_past_axis_m: float = 0.022):
        """camera_position: () -> (3,) position in robot_base of the camera the point cloud comes from."""
        self.camera_position = camera_position
        self.ik = ik or OmxIK(FORWARD_LIMITS, n_random_seeds=4)
        self.collision = SelfCollision()
        self.height_fraction, self.height_range_m = height_fraction, height_range_m
        self.retreat_m, self.above_m, self.lift_m, self.max_width_m = retreat_m, above_m, lift_m, max_width_m
        # end_effector_link is the fingerTIP line, ~16-19 mm ahead of the middle of the pads (grasp.py). With the tips ON the axis the
        # pads close behind it and squeeze a round object out forward (seen 2026-12-10, seed 0: jaws closed to empty).
        self.tip_past_axis_m = tip_past_axis_m

    def _runs_into_itself(self, solve, ends, pre, T, lift) -> bool:
        """The solved end poses plus the points a program passes through between them (straight Cartesian lines)."""
        between = []
        for a, b, fractions in ((pre, T, (0.25, 0.5, 0.75)), (T, lift, (0.5,))):
            for f in fractions:
                M = a.copy()
                M[:3, 3] = (1 - f) * a[:3, 3] + f * b[:3, 3]
                between.append(solve(M))
        return any(self.collision.colliding_pairs(r.joint_positions) for r in [*ends, *between] if r.ok)

    def generate_grasps(self, point_cloud, *, scene_point_cloud=None, geometry=None, max_candidates=None):
        from cap_harness.contracts import GraspCandidate, GraspSet
        from cap_harness.errors import ApiError, ErrorCode
        from cap_harness.geometry import matrix_to_pose

        def fail(message, **details):
            return GraspSet(ok=False, error=ApiError(ErrorCode.NOT_FOUND, message, details=details))

        if point_cloud.frame != BASE_FRAME:
            return fail(f"point cloud must be in {BASE_FRAME!r}, got {point_cloud.frame!r}")
        P = np.asarray(point_cloud.points, float)
        if len(P):
            P = P[np.linalg.norm(P[:, :2] - np.median(P[:, :2], axis=0), axis=1) < 0.12]     # drop depth bleed far behind the object
        if len(P) < 50:
            return fail(f"too few object points ({len(P)})")
        z_lo, z_hi = np.percentile(P[:, 2], [2, 98])
        height = float(z_hi - z_lo)
        nominal = float(np.clip(self.height_fraction * height, *self.height_range_m))
        view = np.median(P[:, :2], axis=0) - np.asarray(self.camera_position(), float)[:2]
        view /= np.linalg.norm(view)
        across = np.array([-view[1], view[0]])

        out, rejected = [], {"thin_slice": 0, "too_wide": 0, "unreachable": 0, "self_collision": 0}
        plan = [("along", v) for v in VARIANTS] + [("above", v) for v in ABOVE_VARIANTS]
        for rank, (mode, (pitch_deg, dz)) in enumerate(plan):
            if mode == "above" and out:
                break
            z = float(z_lo) + nominal + dz
            S = P[np.abs(P[:, 2] - z) < 0.025]
            if len(S) < 20:
                rejected["thin_slice"] += 1
                continue
            a_lo, a_hi = np.percentile(S[:, :2] @ across, [2, 98])
            width = float(a_hi - a_lo)
            if width > self.max_width_m:
                rejected["too_wide"] += 1
                continue
            near = np.percentile(S[:, :2] @ view, 2)
            centre = across * (a_lo + a_hi) / 2 + view * (near + width / 2)
            yaw = float(np.arctan2(centre[1] - fk._PAN_AXIS_XY[1], centre[0] - fk._PAN_AXIS_XY[0]))
            T = np.eye(4)
            T[:3, :3] = Rot.from_euler("ZY", [yaw, np.radians(pitch_deg)]).as_matrix()
            T[:3, 3] = np.array([centre[0], centre[1], z]) + self.tip_past_axis_m * np.array([np.cos(yaw), np.sin(yaw), 0.0])
            pre_offset = -self.retreat_m * T[:3, 0] if mode == "along" else np.array([0.0, 0.0, self.above_m])
            pre, lift = T.copy(), T.copy()
            pre[:3, 3] += pre_offset
            lift[2, 3] += self.lift_m
            state = SimpleNamespace(joint_positions={"primary": np.array([yaw, -0.5, 0.5, 0.5, 0.0])})
            solve = lambda M: self.ik.solve_ik(matrix_to_pose(M, frame=BASE_FRAME), state)  # noqa: E731
            ends = [solve(M) for M in (pre, T, lift)]
            if not all(r.ok for r in ends):
                rejected["unreachable"] += 1
                continue
            if self._runs_into_itself(solve, ends, pre, T, lift):
                rejected["self_collision"] += 1
                continue
            out.append(GraspCandidate(pose=matrix_to_pose(T, frame=BASE_FRAME), score=1.0 - 0.05 * rank, width_m=width,
                                      approach_distance_m=float(np.linalg.norm(pre_offset)),
                                      metadata={"approach": mode, "pre_grasp_offset_m": [float(v) for v in pre_offset],
                                                "pitch_deg": pitch_deg, "height_above_base_of_object_m": nominal + dz,
                                                "object_height_m": height}))
            if max_candidates and len(out) >= max_candidates:
                break
        if not out:
            return fail("no reachable radial grasp for this object", object_height_m=height, **rejected)
        return GraspSet(ok=True, grasps=out, diagnostics=rejected)
