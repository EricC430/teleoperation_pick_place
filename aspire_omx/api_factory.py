"""Assemble ASPIRE's CapApi for the OMX-F sim with what exists today: our adapter + our 5-DOF IK + ASPIRE's own joint interpolation.

No planning service is needed for this minimal version:
  - MotionStrategy only accepts ik_solver in {pyroki, curobo, mink}; OmxIK is registered under the key "pyroki" (a NAME, nothing of
    PyRoki is used; the PyRoki service is hardcoded to Panda).
  - trajectory_planner="interpolation" is ASPIRE's built-in straight line in joint space (api.py plan_motion), NO collision checking:
    the Trajectory it returns has collision_aware=False and the PlanningScene is ignored.
  - segmentation (SAM3) and grasp (Contact-GraspNet) providers are NOT set here: pass them when those services run.
"""
from __future__ import annotations

import numpy as np

from .ik import OmxIK


def build_api(adapter, *, ik: OmxIK | None = None, segmentation_provider=None, grasp_providers=None, home_joint_positions=None, **kw):
    from cap_harness.api import CapApi
    from cap_harness.contracts import MotionStrategy

    return CapApi(
        adapter,
        segmentation_provider=segmentation_provider,
        grasp_providers=grasp_providers,
        ik_providers={"pyroki": ik or OmxIK()},
        default_motion_strategy=MotionStrategy(ik_solver="pyroki", trajectory_planner="interpolation", pose_planner="composed"),
        default_camera="front-left",
        home_joint_positions=home_joint_positions,
        **kw,
    )
