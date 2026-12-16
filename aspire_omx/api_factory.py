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

from .ik import FORWARD_LIMITS, OmxIK


def omx_tool_registry():
    """ToolRegistry for `api.register_tools()`. CapApi also offers the adapter's get_controller_metadata hook as the extension
    "omx.get_controller_metadata", and ASPIRE's registry refuses any prefix but its own embodiments; programs do not need it, so
    omx.* extensions are skipped (CapApi still reads the hook directly)."""
    from cap_harness.registry import ToolRegistry

    class OmxToolRegistry(ToolRegistry):
        def register(self, function=None, *, name=None, **kw):
            if name and name.startswith("omx."):
                return None
            return super().register(function, name=name, **kw)

    return OmxToolRegistry()


def build_api(adapter, *, ik: OmxIK | None = None, segmentation_provider=None, grasp_providers=None, home_joint_positions=None, **kw):
    from cap_harness.api import CapApi
    from cap_harness.contracts import MotionStrategy

    return CapApi(
        adapter,
        segmentation_provider=segmentation_provider,
        grasp_providers=grasp_providers,
        ik_providers={"pyroki": ik or OmxIK(FORWARD_LIMITS)},
        default_motion_strategy=MotionStrategy(ik_solver="pyroki", trajectory_planner="interpolation", pose_planner="composed"),
        default_camera="front-left",
        home_joint_positions=home_joint_positions,
        **kw,
    )
