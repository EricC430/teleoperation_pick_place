"""Register the OMX-F as an ASPIRE (cap_harness) embodiment, at run time, without editing ASPIRE.

Why this exists  [已查證 2026-12-10, ~/ASPIRE @ fa00f0e]
-----------------------------------------------------------
`cap_harness.contracts.JOINT_DIMENSIONS` is a closed table {behavior: 7, libero: 7, robosuite: 7, yam_real: 6}.
`RobotState`, `ArmCommand`, `Trajectory`, ... all call `_joint_dimension(embodiment)`, which raises
`ValueError: unsupported embodiment 'omx'` for any other name, and array validators reject a joint count that is not in
`SUPPORTED_JOINT_DIMENSIONS`. Only contracts.py reads those two globals (grep over src/cap_harness), and it reads them at
CALL time, so rebinding the module attributes is enough. The clean fix is two lines in ASPIRE's contracts.py; this helper
is the stop-gap that keeps ASPIRE untouched while we find out whether the approach is worth a fork.

It does NOT touch the other places a new embodiment has to be listed (run.py / cli.py benchmark whitelists, registry.py
`_APPROVED_EMBODIMENT_PREFIXES`). Those only matter once the adapter is wired into `cap-harness run`.
"""

from __future__ import annotations

from types import MappingProxyType

OMX_EMBODIMENT = "omx"
OMX_ARM_JOINTS = 5          # joint1..joint5 (pan, lift, elbow, wrist flex, wrist roll); the gripper is separate
OMX_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5")
BASE_FRAME = "robot_base"   # = the pose of URDF link0 in the sim world (see replay_reader)


def register_omx_embodiment() -> None:
    """Idempotently add ``omx`` (5 joints) to cap_harness' embodiment table."""
    from cap_harness import contracts as C

    if C.JOINT_DIMENSIONS.get(OMX_EMBODIMENT) == OMX_ARM_JOINTS:
        return
    dims = dict(C.JOINT_DIMENSIONS)
    dims[OMX_EMBODIMENT] = OMX_ARM_JOINTS
    C.JOINT_DIMENSIONS = MappingProxyType(dims)
    C.SUPPORTED_JOINT_DIMENSIONS = frozenset(dims.values())
