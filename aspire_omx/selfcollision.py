"""Does the OMX-F run into itself at a joint configuration? Mesh-mesh test (FCL) on the 8 STL files the URDF uses as colliders.

The sim collides the same meshes (as SDFs, self-collision on), and 5-DOF IK knows nothing about it: on 2026-12-10 seeds 135 and 138
picked a pre-grasp with the wrist inside the base and the arm stalled there (docs/worklog/2026-12-10_aspire_omx_pipeline.md section 10).

Pairs joined by a joint are skipped (they always touch, and PhysX skips them too), as are the two fingers (closing them is not a fault).
The meshes are not in this repo: ROBOTIS open_manipulator_description, default under ~/isaaclab_volume (env OMX_MESH_DIR).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .ik import fk

MESH_DIR = Path(os.environ.get("OMX_MESH_DIR", Path.home() / "isaaclab_volume/assets/open_manipulator_description/meshes/omx_f"))
MESHES = ("follower_01_base", "follower_02_base_tilt_Revised", "follower_03_middle_verticle", "follower_04_middle_horizontal",
          "follower_05_tip", "follower_06_pan_Revised", "follower_07_gripper_motorized", "follower_08_gripper_gear")   # link0..link7
FINGER_ORIGINS = ((0.0295, 0.0075, 0.0), (0.0295, -0.0108, 0.0))     # gripper_joint_1/2 in link5, both about z, joint2 mimics -1
PARENT = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5}
PAIRS = tuple((i, j) for j in range(8) for i in range(j) if PARENT.get(j) != i and (i, j) != (6, 7))


class SelfCollision:
    def __init__(self, mesh_dir: Path = MESH_DIR):
        import fcl
        import trimesh
        self._fcl = fcl
        self.objects = []
        for name in MESHES:
            m = trimesh.load(Path(mesh_dir) / f"{name}.stl")
            model = fcl.BVHModel()
            model.beginModel(len(m.vertices), len(m.faces))
            model.addSubModel(np.asarray(m.vertices, float) * 0.001, np.asarray(m.faces))      # the STLs are in mm
            model.endModel()
            self.objects.append(fcl.CollisionObject(model, fcl.Transform()))

    def colliding_pairs(self, q5, finger_rad: float = 0.6) -> list[tuple[int, int]]:
        """q5: joint1..5 [rad]; finger_rad: gripper_joint_1 [rad] (about 0.6 when open for the bottle). -> [(link, link), ...]"""
        transforms = [fk.link_transform(list(q5), i) for i in range(6)]
        for origin, sign in zip(FINGER_ORIGINS, (1.0, -1.0)):
            c, s = np.cos(sign * finger_rad), np.sin(sign * finger_rad)
            T = np.array([[c, -s, 0, origin[0]], [s, c, 0, origin[1]], [0, 0, 1, origin[2]], [0, 0, 0, 1.0]])
            transforms.append(transforms[5] @ T)
        for obj, T in zip(self.objects, transforms):
            obj.setTransform(self._fcl.Transform(T[:3, :3], T[:3, 3]))
        return [(i, j) for i, j in PAIRS
                if self._fcl.collide(self.objects[i], self.objects[j], self._fcl.CollisionRequest(), self._fcl.CollisionResult())]
