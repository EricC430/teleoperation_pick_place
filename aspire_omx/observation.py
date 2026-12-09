"""Raw sim data -> ASPIRE Observation. Shared by the offline reader (replay_reader.py) and the live adapter (env_adapter.py).

One place owns the conventions (see replay_reader.py's module docstring for the full list): world = sim table frame,
``robot_base`` = pose of URDF link0, OpenCV camera axes, depth in metres, images resampled onto the ideal pinhole of K.

Inputs are plain arrays: RGB uint8 (H, W, 3), depth uint16 millimetres (H, W; 0 = no surface), and the link poses AT THE TIME OF
THE IMAGE as a (10, 7) array of [x y z qw qx qy qz] in the log order of physics_replay's LINK_BODIES.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .embodiment import BASE_FRAME, OMX_EMBODIMENT, OMX_JOINT_NAMES, register_omx_embodiment

LINKS = ("world", "link0", "link1", "link2", "link3", "link4", "link5", "end_effector_link", "link6", "link7")
GRIPPER_CLOSED_RAD = 0.0122   # 0.7 deg: "fingers touching" (sim/joint_mapping.py, CAD)       [未確認 on hardware]
GRIPPER_OPEN_RAD = 1.7453     # 100 deg: factory upper limit (sim/omx_constants.py)           [未確認 on hardware]
CAMERAS = ("front-left", "wrist")


def row_to_mat(row7) -> np.ndarray:
    """physics_log pose rows are [x, y, z, qw, qx, qy, qz]."""
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat([row7[4], row7[5], row7[6], row7[3]]).as_matrix()
    T[:3, 3] = row7[:3]
    return T


def ext_matrix(path: Path, *, table_z: bool) -> np.ndarray:
    """Same as dr_render.ext_matrix: camera -> world (OpenCV axes), optionally dropping the table height."""
    X = json.loads(Path(path).read_text())
    q = X["quat_wxyz"]
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    T[:3, 3] = X["pos_m"]
    if table_z:
        T[2, 3] -= X.get("table_top_z", 0.0)
    return T


@dataclass
class ObsConfig:
    repo_root: Path
    undistort: bool = True
    gripper_closed_rad: float = GRIPPER_CLOSED_RAD
    gripper_open_rad: float = GRIPPER_OPEN_RAD
    camera_frame_names: dict = field(default_factory=lambda: {"front-left": "front_left_camera", "wrist": "wrist_camera"})

    def grip_to_norm(self, q_finger_rad: float) -> float:
        return float(np.clip((q_finger_rad - self.gripper_closed_rad) / (self.gripper_open_rad - self.gripper_closed_rad), 0.0, 1.0))

    def norm_to_grip_rad(self, g: float) -> float:
        return float(self.gripper_closed_rad + g * (self.gripper_open_rad - self.gripper_closed_rad))


class ObservationBuilder:
    def __init__(self, cfg: ObsConfig, cameras_cfg: dict, dr_params: dict):
        """cameras_cfg = dr_config.json["cameras"]; dr_params = the render's manifest["dr"]["params"] (jitter / pose override)."""
        register_omx_embodiment()
        self.cfg = cfg
        sys.path.insert(0, str(cfg.repo_root / "sim"))
        import camera_distortion as cd  # noqa: E402  (pure numpy)

        self._cd = cd
        R = cfg.repo_root
        self.model = {"front-left": cd.load_model(R / cameras_cfg["front_left_intr"]), "wrist": cd.load_model(R / cameras_cfg["wrist_intr"])}
        self.camera_ext_files = {"front_left": cameras_cfg["front_left_ext"], "wrist": cameras_cfg["wrist_ext"]}
        self._T_fl = self._front_left_world(R / cameras_cfg["front_left_ext"], dr_params)
        self._X5C = ext_matrix(R / cameras_cfg["wrist_ext"], table_z=False)
        self._maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _front_left_world(ext_path: Path, s: dict) -> np.ndarray:
        """dr_render.py: T = TFL; a recorded wide pose replaces it, else jitter t / r is applied."""
        T = ext_matrix(ext_path, table_z=True)
        if s.get("front_left_pose"):
            T[:3, :3] = np.array(s["front_left_pose"]["R"]); T[:3, 3] = s["front_left_pose"]["pos"]
        else:
            j = s["front_left_jitter"]
            T[:3, 3] += np.array(j["t"]); T[:3, :3] = Rot.from_rotvec(j["r"]).as_matrix() @ T[:3, :3]
        return T

    # ------------------------------------------------------------------
    def intrinsics(self, cam: str) -> np.ndarray:
        return np.array(self.model[cam].K, float)

    def base_pose(self, link_poses) -> np.ndarray:
        return row_to_mat(link_poses[LINKS.index("link0")])

    def camera(self, cam: str, rgb: np.ndarray, depth_mm: np.ndarray, link_poses, t: float):
        from cap_harness.contracts import CameraObservation
        from cap_harness.geometry import matrix_to_pose

        m = self.model[cam]
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.shape != (m.height, m.width, 3) or np.asarray(depth_mm).shape != (m.height, m.width):
            raise ValueError(f"{cam}: rgb {rgb.shape}/{rgb.dtype} depth {np.asarray(depth_mm).shape} do not match the lens model {(m.height, m.width)}")
        depth_mm = np.asarray(depth_mm)
        if depth_mm.dtype != np.uint16:
            raise ValueError(f"{cam} depth must be uint16 millimetres")
        depth = depth_mm.astype(np.float32) / 1000.0
        if self.cfg.undistort:
            mx, my = self._ideal_maps(cam)
            rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            depth = cv2.remap(depth, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        T_wc = self._T_fl if cam == "front-left" else row_to_mat(link_poses[LINKS.index("link5")]) @ self._X5C
        T_bc = np.linalg.inv(self.base_pose(link_poses)) @ T_wc
        return CameraObservation(
            rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
            depth_m=np.ascontiguousarray(depth, dtype=np.float64),
            intrinsics=self.intrinsics(cam),
            frame=self.cfg.camera_frame_names[cam],
            camera_pose=matrix_to_pose(T_bc, frame=BASE_FRAME),
            timestamp_s=t,
        )

    def robot_state(self, q_sim, link_poses, velocity, t: float):
        """q_sim: >= 6 values (joint1..5, gripper_joint_1, ...); link_poses: the CURRENT frame's."""
        from cap_harness.contracts import RobotState
        from cap_harness.geometry import matrix_to_pose

        q = np.asarray(q_sim, float)
        ee = matrix_to_pose(np.linalg.inv(self.base_pose(link_poses)) @ row_to_mat(link_poses[LINKS.index("end_effector_link")]), frame=BASE_FRAME)
        return RobotState(
            joint_positions=q[:5],
            joint_velocities=np.asarray(velocity, float),
            end_effector_poses=ee,
            gripper_positions=self.cfg.grip_to_norm(q[5]),
            base_frame=BASE_FRAME,
            joint_names=OMX_JOINT_NAMES,
            timestamp_s=t,
            embodiment=OMX_EMBODIMENT,
        )

    def object_pose_base(self, cup_pose7, link_poses) -> np.ndarray:
        """Object pose in robot_base. For CHECKS ONLY: an adapter must never hand this to a generated program."""
        return np.linalg.inv(self.base_pose(link_poses)) @ row_to_mat(cup_pose7)

    def _ideal_maps(self, cam: str):
        """cv2.remap maps: for each pixel of the IDEAL pinhole image (K), the source pixel in the real-lens image."""
        if cam not in self._maps:
            m = self.model[cam]
            u, v = np.meshgrid(np.arange(m.width, dtype=np.float64), np.arange(m.height, dtype=np.float64))
            src = self._cd.distort_pixels(np.stack([u.ravel(), v.ravel()], 1), m)
            self._maps[cam] = (src[:, 0].reshape(u.shape).astype(np.float32), src[:, 1].reshape(u.shape).astype(np.float32))
        return self._maps[cam]
