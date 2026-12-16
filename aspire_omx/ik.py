"""5-DOF inverse kinematics for the OMX-F, as an ASPIRE `IKProvider` (protocols.IKProvider.solve_ik).

Frames: target_pose is the pose of `end_effector_link` in `robot_base` (= link0), the same frame/link
`ObservationBuilder.robot_state` reports in `end_effector_poses`. Kinematics = reach_logger/fk.py (URDF chain, URDF radians,
i.e. the sim's joint frame).

What a 5-joint arm can and cannot do (derivation, 已查證 by the chain in fk.py):
  joint1 = yaw about z; joint2-4 = pitch about the SAME horizontal axis direction (y), so they move in one vertical plane;
  joint5 = roll about the tool's x axis. So the reachable orientations are  Rz(yaw) Ry(pitch) Rx(roll)  only: the tool's
  x axis must lie in the vertical plane that contains the pan axis and the target point (no lateral tilt). A 6-DOF pose
  whose x axis leaves that plane has NO solution. ASPIRE's contract says "solves a requested pose exactly ... without pose
  substitution", so such a target returns IK_UNREACHABLE with the residual in details; it is never silently projected.
  `OmxIK.nearest_reachable()` is a separate, explicit call for a caller that wants the nearest reachable pose.

Method: damped least squares on the 6-D pose error from several seeds (the current state first, so the solution stays
near the arm's configuration), accepted only under `pos_tol_m` / `rot_tol_rad`. No planning here (no collision check).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from .embodiment import BASE_FRAME, OMX_EMBODIMENT, register_omx_embodiment

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from reach_logger import fk  # noqa: E402

# SIM-frame limits [rad], from what the sim does (已查證 2026-12-10, live test): commanded to elbow 106 deg the sim stops at 98.2 deg, and
# S10's 40 closed-loop logs never exceed elbow 99.3 / lift -120.9 deg. Elbow hi is therefore ~98.5-99.5 (the sim reset pose itself has 98.8) (= factory 90 + the fit's +8 deg
# offset, 推論). Others: factory ranges (lift -120..90, wrist flex +-100, pan/roll wide); not measured in the sim frame. [未確認]
# Pass the real limits to `OmxIK(limits_rad=...)` once measured. NOT the factory table as is (other frame, see env_adapter).
DEFAULT_LIMITS = (np.radians([-270.0, -121.0, -120.0, -100.0, -270.0]), np.radians([270.0, 90.0, 99.5, 100.0, 270.0]))

# Forward-facing solutions only: pan within +-100 deg and roll within +-90 deg. With the full ranges, a target close to the base gets
# an over-the-shoulder solution (pan turned ~180 deg) that the arm does not reach (2026-12-10 baseline, 4 of 4 checked).
FORWARD_LIMITS = (np.radians([-100.0, -121.0, -120.0, -100.0, -90.0]), np.radians([100.0, 90.0, 99.5, 100.0, 90.0]))


def pose_to_matrix(position, quaternion_wxyz) -> np.ndarray:
    w, x, y, z = quaternion_wxyz
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = position
    return T


def fk_matrix(q5) -> np.ndarray:
    return fk.ee_transform(list(q5))


def _pose_error(q, T_goal: np.ndarray, rot_weight: float) -> np.ndarray:
    T = fk_matrix(q)
    e_p = T[:3, 3] - T_goal[:3, 3]
    e_r = Rot.from_matrix(T[:3, :3] @ T_goal[:3, :3].T).as_rotvec()     # world-frame rotation taking goal to current
    return np.concatenate([e_p, rot_weight * e_r])


class OmxIK:
    """`IKProvider` for the OMX-F. `arm` must be "primary"."""

    def __init__(self, limits_rad=DEFAULT_LIMITS, *, pos_tol_m: float = 0.002, rot_tol_rad: float = np.radians(1.0),
                 rot_weight: float = 0.1, n_random_seeds: int = 12, seed: int = 0):
        register_omx_embodiment()
        self.lo, self.hi = (np.asarray(limits_rad[0], float), np.asarray(limits_rad[1], float))
        self.pos_tol_m, self.rot_tol_rad, self.rot_weight = pos_tol_m, rot_tol_rad, rot_weight
        self.n_random_seeds, self._rng = n_random_seeds, np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def solve_ik(self, target_pose, robot_state, *, arm: str = "primary"):
        from cap_harness.contracts import IKResult
        from cap_harness.errors import ApiError, ErrorCode

        if arm != "primary":
            return self._fail(ErrorCode.INVALID_REQUEST, f"OMX has one arm, 'primary'; got {arm!r}")
        if target_pose.frame != BASE_FRAME:
            return self._fail(ErrorCode.INVALID_REQUEST, f"target pose must be in frame {BASE_FRAME!r}, got {target_pose.frame!r}")
        q_now = np.asarray(robot_state.joint_positions["primary"] if hasattr(robot_state.joint_positions, "keys") else robot_state.joint_positions, float)
        T_goal = pose_to_matrix(target_pose.position, target_pose.quaternion_wxyz)

        best = None
        for q0 in self._seeds(q_now, T_goal):
            sol = least_squares(_pose_error, q0, args=(T_goal, self.rot_weight), bounds=(self.lo, self.hi), xtol=1e-10, ftol=1e-10)
            T = fk_matrix(sol.x)
            ep = float(np.linalg.norm(T[:3, 3] - T_goal[:3, 3]))
            er = float(np.linalg.norm(Rot.from_matrix(T[:3, :3] @ T_goal[:3, :3].T).as_rotvec()))
            cand = (ep / self.pos_tol_m + er / self.rot_tol_rad, ep, er, sol.x)
            if best is None or cand[0] < best[0] or (cand[0] <= 2.0 and np.linalg.norm(sol.x - q_now) < np.linalg.norm(best[3] - q_now) and best[0] <= 2.0):
                best = cand
            if ep <= self.pos_tol_m and er <= self.rot_tol_rad and np.linalg.norm(sol.x - q_now) < 0.5 and best[0] <= 2.0:
                break            # a solution close to the current configuration: take it
        _, ep, er, q = best
        diag = {"pos_error_m": ep, "rot_error_rad": er, "joint_distance_rad": float(np.linalg.norm(q - q_now))}
        if ep <= self.pos_tol_m and er <= self.rot_tol_rad:
            return IKResult(ok=True, joint_positions=q, arm=arm, diagnostics=diag, embodiment=OMX_EMBODIMENT)
        pos_only = self._solve(T_goal, q, 0.0)                      # can the POSITION alone be met?
        pos_ok = float(np.linalg.norm(fk_matrix(pos_only)[:3, 3] - T_goal[:3, 3])) <= self.pos_tol_m
        diag["position_reachable"] = pos_ok
        reason = ("orientation not reachable with 5 joints (tool x axis must lie in the vertical plane through the pan axis)"
                  if pos_ok else "position out of reach")
        return IKResult(ok=False, arm=arm, diagnostics=diag, embodiment=OMX_EMBODIMENT,
                        error=ApiError(ErrorCode.IK_UNREACHABLE, f"{reason}: residual {ep * 1000:.1f} mm, {np.degrees(er):.1f} deg",
                                       details=diag))

    def nearest_reachable(self, target_pose, robot_state, *, rot_weight: float = 0.01):
        """Explicit substitution (NOT what solve_ik does): (Pose, joint_positions) of the closest pose the arm can make,
        position weighted 100x over orientation (rot_weight=0.01) so the position is held. For a caller that decides to accept a tilted-away grasp."""
        from cap_harness.geometry import matrix_to_pose
        q_now = np.asarray(robot_state.joint_positions["primary"], float)
        T_goal = pose_to_matrix(target_pose.position, target_pose.quaternion_wxyz)
        q = min((self._solve(T_goal, q0, rot_weight) for q0 in self._seeds(q_now, T_goal)),
                key=lambda q: np.linalg.norm(_pose_error(q, T_goal, rot_weight)))
        return matrix_to_pose(fk_matrix(q), frame=BASE_FRAME), q

    def _solve(self, T_goal, q0, rot_weight):
        return least_squares(_pose_error, q0, args=(T_goal, rot_weight), bounds=(self.lo, self.hi), xtol=1e-10, ftol=1e-10).x

    # ------------------------------------------------------------------
    def _seeds(self, q_now, T_goal):
        yield np.clip(q_now, self.lo, self.hi)
        p = T_goal[:3, 3]; ax, ay = fk._PAN_AXIS_XY
        yaw = float(np.arctan2(p[1] - ay, p[0] - ax))
        for lift, elbow, flex in ((-1.0, 1.0, 1.0), (-1.9, 1.7, 1.4), (-0.5, 0.5, 0.5), (0.3, -0.3, 1.0)):
            yield np.clip(np.array([yaw, lift, elbow, flex, q_now[4]]), self.lo, self.hi)
        for _ in range(self.n_random_seeds):
            yield self._rng.uniform(self.lo, self.hi) * np.array([0.3, 1, 1, 1, 0.3]) + np.array([yaw, 0, 0, 0, 0])

    @staticmethod
    def _fail(code, message):
        from cap_harness.contracts import IKResult
        from cap_harness.errors import ApiError
        return IKResult(ok=False, arm="primary", embodiment=OMX_EMBODIMENT, error=ApiError(code, message))
