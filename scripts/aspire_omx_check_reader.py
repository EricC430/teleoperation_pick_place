"""Check aspire_omx.replay_reader on one rendered replay.

  PYTHONPATH=~/ASPIRE/src:<repo> uv run --no-project --with numpy --with scipy --with opencv-python-headless \
      python -I scripts/aspire_omx_check_reader.py <render_dir> <physics_log.json> [frame ...]

1. Build the ASPIRE Observation for each frame (its own validators run in the constructors).
2. Integration check with ASPIRE's OWN geometry.mask_to_point_cloud: take a small window around where the bottle's logged
   centre projects, back-project to a robot_base point cloud, move it into the object frame and report the horizontal distance
   of those points from the bottle axis. A pixel on the bottle's visible surface is ~one body radius (0.035 m) from the axis;
   the check therefore exercises depth + undistortion + intrinsics + extrinsics + base frame + logged object pose together.
"""

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))   # python -I ignores PYTHONPATH
from aspire_omx.replay_reader import CAMERAS, OmxReplay  # noqa: E402

from cap_harness.contracts import Segmentation  # noqa: E402
from cap_harness.geometry import mask_to_point_cloud, pose_to_matrix  # noqa: E402

BODY_RADIUS_M = 0.035        # sim/dr objects.json: body dia 7.0 cm at the widest point
OBJ_COM_Z_M = 0.1116         # objects.json mass_props.com[2]


def main(render_dir, log, frames):
    rp = OmxReplay(render_dir, log)
    print("extrinsics used:", rp.camera_ext_files)
    for f in frames or rp.frames[1:3]:
        obs = rp.observation(f)
        rs = obs.robot_state
        print(f"\n=== frame {f}  t={obs.timestamp_s:.2f}s  embodiment={rs.embodiment}")
        print("  joints[rad]", np.round(rs.joint_positions["primary"], 3), " vel", np.round(rs.joint_velocities["primary"], 2),
              " gripper", round(rs.gripper_positions["primary"], 3))
        print("  EE in robot_base: pos", np.round(rs.end_effector_poses["primary"].position, 4),
              "quat", np.round(rs.end_effector_poses["primary"].quaternion_wxyz, 3))
        T_ob = rp.object_pose_base(f)                       # object -> robot_base (checks only)
        for cam in CAMERAS:
            c = obs.cameras[cam]
            T_bc = pose_to_matrix(c.camera_pose)
            d = c.depth_m
            print(f"  [{cam}] rgb {c.rgb.shape} depth {d.shape} valid {np.mean(d > 0) * 100:.1f}% range {d[d > 0].min():.3f}-{d.max():.3f} m"
                  f"  cam in base {np.round(c.camera_pose.position, 3)}")
            centre_b = T_ob @ np.array([0, 0, OBJ_COM_Z_M, 1.0])
            pc = np.linalg.inv(T_bc) @ centre_b
            if pc[2] <= 0:
                print("      bottle centre is behind this camera"); continue
            u, v = (c.intrinsics @ (pc[:3] / pc[2]))[:2]
            H, W = d.shape
            if not (12 <= u < W - 12 and 12 <= v < H - 12):
                print(f"      bottle centre projects outside the image ({u:.0f},{v:.0f})"); continue
            mask = np.zeros((H, W), bool); mask[int(v) - 8:int(v) + 9, int(u) - 8:int(u) + 9] = True
            seg = Segmentation(mask=mask, label="bottle", score=1.0, camera_name=cam, frame=c.frame)
            cloud = mask_to_point_cloud(c, seg, target_frame="robot_base")
            P = cloud.points
            Po = (np.linalg.inv(T_ob) @ np.c_[P, np.ones(len(P))].T).T[:, :3]
            r = np.hypot(Po[:, 0], Po[:, 1])
            print(f"      window at ({u:.0f},{v:.0f}): {len(P)} pts, distance from bottle axis median {np.median(r)*1000:.1f} mm "
                  f"(p10 {np.percentile(r, 10)*1000:.1f}, p90 {np.percentile(r, 90)*1000:.1f}); body radius {BODY_RADIUS_M*1000:.0f} mm; "
                  f"height in object frame {np.median(Po[:, 2])*1000:.0f} mm (centre {OBJ_COM_Z_M*1000:.0f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
