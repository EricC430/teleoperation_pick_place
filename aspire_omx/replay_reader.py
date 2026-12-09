"""Read one rendered sim replay (RGB + depth + physics log) as ASPIRE ``Observation`` objects.

This is the OFFLINE read half: it turns the files that `sim/dr_render.py` (with ``save_depth=1``) and `sim/physics_replay.py`
already wrote into the typed observations ASPIRE's tools consume. It never steps or controls anything. The live, closed-loop
adapter is env_adapter.py; both build observations through observation.ObservationBuilder, so the conventions are identical:

  * World = the sim table frame (z = 0 is the table). ``robot_base`` = the pose of URDF ``link0`` in it (incl. its ~2 deg tilt).
  * Camera frames are OpenCV (x right, y down, z forward); ``camera_pose`` = camera -> ``robot_base``.
  * front-left = the extrinsics file in the render's config (z shifted by its table_top_z) + the jitter / pose override recorded
    in manifest["dr"]["params"]; wrist = pose(link5) @ X5C (dr_render.py's own formula).
  * Depth in metres (z along the optical axis) from the uint16-mm PNG; 0 = no surface. RGB and depth are resampled onto the
    ideal pinhole grid (``undistort=True``) because ASPIRE back-projects with a plain pinhole; depth is resampled NEAREST.

Inputs: render_dir (<out>/<object_id>_<episode>_v<k>/ with manifest.json, <cam>/*.jpg, <cam>_depth/*.png), the physics_log.json of
the replay that produced it, and optionally the dr_config.json used (default <render_dir>/../../dr_config.json).

What is NOT verified  [未確認]: the gripper normalisation range (see observation.py), and joint velocities (finite difference of
q_sim over the dataset frame period; the log has none).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .observation import CAMERAS, LINKS, ObsConfig, ObservationBuilder, row_to_mat


class OmxReplay:
    """One rendered variant, addressable by source-frame index."""

    def __init__(self, render_dir, physics_log, *, config_path=None, cfg: ObsConfig | None = None):
        self.cfg = cfg or ObsConfig(repo_root=Path(__file__).resolve().parents[1])
        self.render_dir = Path(render_dir)
        self.manifest = json.loads((self.render_dir / "manifest.json").read_text())
        if self.manifest.get("serve"):
            raise ValueError("a serve-mode manifest has no frames; pass a replay render")
        self.fps = float(self.manifest["dataset_fps"])
        if float(self.manifest.get("render_lag_frames", 0.0)) != 0.0:
            raise NotImplementedError("render_lag_frames != 0 needs pose interpolation; not implemented (config uses 0.0)")
        log = json.loads(Path(physics_log).read_text())
        assert [p.rsplit("/", 1)[-1] for p in log["link_bodies"]] == list(LINKS), "unexpected link order"
        self._rows = {r["frame"]: r for r in log["log"]}
        self._rows[0] = log["log"][0]                      # dr_render: frame 0 = the first logged pose
        self._frames = {f["frame_index"]: f for f in self.manifest["frames"]}
        cfg_path = Path(config_path) if config_path else self.render_dir.parent.parent / "dr_config.json"
        self.builder = ObservationBuilder(self.cfg, json.loads(cfg_path.read_text())["cameras"], self.manifest["dr"]["params"])
        self.camera_ext_files = self.builder.camera_ext_files

    @property
    def frames(self) -> list[int]:
        return sorted(self._frames)

    def intrinsics(self, cam: str) -> np.ndarray:
        return self.builder.intrinsics(cam)

    def link_poses(self, frame: int) -> np.ndarray:
        return np.asarray(self._rows[frame]["link_poses"], float)

    def base_pose(self, frame: int) -> np.ndarray:
        return self.builder.base_pose(self.link_poses(frame))

    def object_pose_base(self, frame: int) -> np.ndarray:
        """Logged object pose in robot_base. For CHECKS only: a real adapter must never hand this to a program."""
        return self.builder.object_pose_base(self._rows[frame]["cup_pose"], self.link_poses(frame))

    def robot_state(self, frame: int):
        return self.builder.robot_state(self._rows[frame]["q_sim"], self.link_poses(frame), self._velocity(frame), frame / self.fps)

    def camera(self, frame: int, cam: str):
        rec = self._frames[frame]
        rgb = cv2.cvtColor(cv2.imread(str(self.render_dir / rec[f"image_{cam}"])), cv2.COLOR_BGR2RGB)
        d_png = cv2.imread(str(self.render_dir / rec[f"depth_{cam}"]), cv2.IMREAD_UNCHANGED)
        if d_png is None or d_png.dtype != np.uint16:
            raise ValueError(f"{cam} depth for frame {frame} missing or not uint16 (was the render made with save_depth=1?)")
        return self.builder.camera(cam, rgb, d_png, self.link_poses(frame), frame / self.fps)

    def observation(self, frame: int):
        from cap_harness.contracts import Observation

        return Observation(
            cameras={cam: self.camera(frame, cam) for cam in CAMERAS},
            robot_state=self.robot_state(frame),
            task_context=None,
            timestamp_s=frame / self.fps,
        )

    def _velocity(self, frame: int) -> np.ndarray:
        """Central difference of q_sim over the frame period (one-sided at the ends); zeros if no neighbour is logged."""
        lo, hi = (frame - 1 if frame - 1 in self._rows else frame), (frame + 1 if frame + 1 in self._rows else frame)
        if hi == lo:
            return np.zeros(5)
        q = lambda f: np.asarray(self._rows[f]["q_sim"], float)[:5]  # noqa: E731
        return (q(hi) - q(lo)) / ((hi - lo) / self.fps)
