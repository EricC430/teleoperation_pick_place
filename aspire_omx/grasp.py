"""Contact-GraspNet candidate (ASPIRE convention) -> OMX end_effector_link pose.

Verified/assumed (2026-12-10; see scripts/aspire_omx_grasp_live.py for the live check):
  - ASPIRE's client right-multiplies Rz(90) so a candidate is in the Panda hand convention: z = approach, y = jaw closing axis.
    Contact-GraspNet places the fingertip-centre line 0.1034 m ahead of that origin along z (utils.build_6d_grasp).
  - OMX: tool x = approach; the jaws are two revolute fingers about link5's z at y = +0.0075 / -0.0108, so they close along tool y
    (已查證 from the URDF and the finger STLs: the gap between the jaw inner faces is measured along y). The two fingers sit symmetrically
    about y = -0.0016, which is exactly end_effector_link's y.
  - end_effector_link's x (0.09193 in link5) vs the finger STL tips (已查證, scripts' mesh computation): fingertip x = 88-91 mm for a 60-70 mm
    jaw gap (q ~0.5-0.6 rad), so the EE origin is within ~1-4 mm of the fingertip line, but ~16-19 mm AHEAD of the middle of the finger pads.
    `pad_depth_m` shifts the target back along the approach if the pad middle should sit on the Contact-GraspNet contact line.
"""
from __future__ import annotations

import numpy as np

TCP_DEPTH_M = 0.1034
_FLIP = np.diag([1.0, -1.0, -1.0])        # 180 degrees about the approach axis (the jaw pair is symmetric)


def cgn_to_ee_poses(T_grasp: np.ndarray, *, pad_depth_m: float = 0.0, tcp_depth_m: float = TCP_DEPTH_M) -> list[np.ndarray]:
    """The two end_effector_link poses (4x4, grasp frame) that realise the candidate: jaw pair as is and flipped about the approach axis."""
    Rg = T_grasp[:3, :3]
    tcp = T_grasp[:3, 3] + (tcp_depth_m - pad_depth_m) * Rg[:, 2]
    R_ee = np.stack([Rg[:, 2], Rg[:, 1], -Rg[:, 0]], axis=1)
    out = []
    for R in (R_ee, R_ee @ _FLIP):
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tcp
        out.append(T)
    return out
