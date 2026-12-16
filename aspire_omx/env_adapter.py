"""ASPIRE ``EnvironmentAdapter`` for the OMX-F in our Isaac Sim scene (closed loop, control inversion "B1", see backend.py).

    adapter = OmxAdapter()                       # SimConfig() defaults = S10 realism: servo lag/bias and real image delays ON
    obs = adapter.reset({"object_xy_m": [0.24, -0.02]}, seed=1)      # launches Isaac (render server + physics): ~1 min
    adapter.step(RobotAction(...)) / execute_trajectory(traj) / set_gripper(1.0)
    adapter.close()                              # asks physics to finish -> <run_dir>/phys/physics_log.json (the trajectory)

Switches live in SimConfig: ``no_image_delay()`` (fl/wr image delay 0), ``ideal_servo()`` (arm tracks its command exactly).

Conventions: one ``step`` = one 1/15 s frame; joint targets are URDF radians (joint1..5); gripper is normalised 0 (closed) .. 1
(open) through ObsConfig's range. See observation.py / replay_reader.py for frames, depth and what is unverified.

NOT implemented here: the ``ik_request`` hook (the PyRoki service still serves a Panda), synchronized multi-arm trajectories
(single arm).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cap_harness.contracts import (
    ArmCommand,
    ExecutionResult,
    ExecutionStatus,
    Observation,
    RobotAction,
    RobotState,
    StepResult,
    SynchronizedTrajectory,
    TaskContext,
    Trajectory,
)
from cap_harness.errors import ApiError, ErrorCode

from .backend import REPO, RawObs, SimBackend, SimConfig, sample_object_xy
from .embodiment import OMX_EMBODIMENT, register_omx_embodiment
from .success import bin_success
from .observation import CAMERAS, ObservationBuilder, ObsConfig

ARM = "primary"
DEFAULT_LANGUAGE = "pick up the plastic bottle and put it in the bin"      # [未確認] provisional wording, not from the experiment spec


@dataclass
class OmxTaskRef:
    object_xy_m: tuple[float, float] | None = None     # None -> sampled from the seed (backend.sample_object_xy)
    language: str = DEFAULT_LANGUAGE
    task_name: str = "bottle_to_bin"


class OmxAdapter:
    def __init__(self, sim: SimConfig | None = None, obs: ObsConfig | None = None, *, joint_limits_rad=None,
                 start_tolerance_rad: float = 0.1, settle_steps: int = 5, gripper_steps: int = 8,
                 offset_correction: bool = True, offset_gain: float = 0.6, run_observer=None):
        register_omx_embodiment()
        self.run_observer = run_observer                   # cap_harness.artifacts.RunRecorder (on_reset / before_step / after_step), or None
        self.sim_cfg = sim or SimConfig()
        self.obs_cfg = obs or ObsConfig(repo_root=REPO)
        # joint_limits_rad = (lo[5], hi[5]) in the SIM frame (URDF radians). None = no clamp. Not the factory table of
        # sim/omx_constants.py: that one is in the lerobot-calibrated frame (elbow 90 deg) while the sim frame carries the fit's
        # offsets, and S10's own start pose has the elbow at 98.5 deg; clamping with it moved the elbow 8.5 deg at reset.
        self._lo, self._hi = (None, None) if joint_limits_rad is None else (np.asarray(joint_limits_rad[0], float), np.asarray(joint_limits_rad[1], float))
        self.clamp = joint_limits_rad is not None
        self.start_tolerance_rad = start_tolerance_rad     # expected_start vs measured joints before a trajectory runs
        self.settle_steps = settle_steps                   # extra frames holding the last waypoint (servo lag)
        # The servo model leaves a steady joint offset (lift ~2, flex ~2.7 deg, as the real follower does), so an open-loop command ends
        # 10-20 mm from the target and ASPIRE's own tolerance checks (move_to_pose, move_to_joints/go_home) never pass. With
        # offset_correction the adapter keeps a per-joint offset estimate: while the same target is commanded again (a hold: settle
        # steps, move_to_joints' repeated steps) it integrates (target - measured) with gain offset_gain, and it adds the estimate to every
        # command. What a servo loop's integral term does; False = raw open-loop behaviour.
        self.offset_correction, self.offset_gain = offset_correction, offset_gain
        self._bias = np.zeros(5)
        self.gripper_steps = gripper_steps                 # frames a set_gripper ramp lasts
        self._backend: SimBackend | None = None
        self._builder: ObservationBuilder | None = None
        self._raw: RawObs | None = None
        self._obs_cache: Observation | None = None
        self._q_prev: np.ndarray | None = None
        self._q_target = np.zeros(5)
        self._grip_target = 1.0
        self._task: OmxTaskRef = OmxTaskRef()
        self._seed = 0
        self._steps = 0

    # ------------------------------------------------------------------ properties
    @property
    def embodiment(self) -> str:
        return OMX_EMBODIMENT

    @property
    def run_dir(self) -> Path | None:
        return None if self._backend is None else self._backend.run_dir

    # ------------------------------------------------------------------ lifecycle
    def reset(self, task_ref: object, seed: int) -> Observation:
        self.close()
        if isinstance(task_ref, OmxTaskRef):
            self._task = task_ref
        elif isinstance(task_ref, Mapping):
            self._task = OmxTaskRef(**{k: v for k, v in task_ref.items() if k in ("object_xy_m", "language", "task_name")})
        else:
            self._task = OmxTaskRef()
        self._seed = int(seed)
        xy = self._task.object_xy_m if self._task.object_xy_m is not None else sample_object_xy(self._seed)
        self._backend = SimBackend(self.sim_cfg)
        raw = self._backend.start(xy)
        dr_cfg = json.loads((REPO / "sim" / self.sim_cfg.dr_config).read_text())
        self._builder = ObservationBuilder(self.obs_cfg, dr_cfg["cameras"], self._backend.manifest_params)
        self._steps = 0
        self._bias = np.zeros(5)
        self._q_prev = None
        self._ingest(raw)
        self._q_target = raw.q[:5].copy()
        self._grip_target = self.obs_cfg.grip_to_norm(raw.q[5])
        if self.run_observer is not None:
            self.run_observer.on_reset(self.get_observation(), {"seed": self._seed, "object": "bottle"})   # no object position: privileged
        return self.get_observation()

    def close(self) -> None:
        if self._backend is not None:
            self._backend.stop()
            self._backend = None

    # ------------------------------------------------------------------ reads
    def get_task_context(self) -> TaskContext:
        return TaskContext(suite="omx_sim", task_id=0, task_name=self._task.task_name, language=self._task.language, family="omx_pick_place",
                           metadata={"seed": self._seed, "fl_img_delay": self.sim_cfg.fl_img_delay, "wr_img_delay": self.sim_cfg.wr_img_delay})

    def get_observation(self) -> Observation:
        self._require_raw()
        if self._obs_cache is None:
            raw = self._raw
            t = raw.k / self._backend.fps
            cams = {cam: self._builder.camera(cam, raw.images[cam], raw.depth_mm[cam], raw.link_poses_img[cam], t) for cam in CAMERAS}
            self._obs_cache = Observation(cameras=cams, robot_state=self.get_robot_state(), task_context=self.get_task_context(), timestamp_s=t)
        return self._obs_cache

    def get_robot_state(self) -> RobotState:
        self._require_raw()
        raw = self._raw
        vel = np.zeros(5) if self._q_prev is None else (raw.q[:5] - self._q_prev) * self._backend.fps
        return self._builder.robot_state(raw.q, raw.link_poses_now, vel, raw.k / self._backend.fps)

    # ---- optional hooks CapApi looks for with getattr (api.py _controller_step_limits / _planning_context) ----
    def get_controller_metadata(self) -> dict:
        """Per-tick limits for the built-in joint interpolation: 15 Hz, +-0.75 rad/s (= 0.05 rad per tick, the API's own cap).
        Conservative guess, not a servo spec. [未確認]"""
        fps = float(self._backend.fps) if self._backend is not None else 15.0
        return {"action_lower_bounds": np.full(5, -0.75), "action_upper_bounds": np.full(5, 0.75), "control_frequency_hz": fps,
                "control_period_s": 1.0 / fps, "arm_names": (ARM,)}

    def get_planning_context(self):
        from cap_harness.contracts import RobotPlanningContext
        from .embodiment import OMX_JOINT_NAMES
        return RobotPlanningContext(embodiment=OMX_EMBODIMENT, model="omx_f", joint_names={ARM: tuple(OMX_JOINT_NAMES)},
                                    base_transforms={ARM: np.eye(4)}, end_effector_links={ARM: "end_effector_link"})

    def check_success(self) -> bool:
        """PROVISIONAL bottle-in-bin rule (aspire_omx/success.py), on the privileged object pose. For scoring episodes and the
        iterative-debugging loop; never exposed to a generated program. Returns a plain bool: ASPIRE's runner does bool() on it."""
        return self.success_details()[0]

    def success_details(self) -> tuple[bool, dict]:
        """Same rule, with the numbers behind it. Privileged, like check_success()."""
        self._require_raw()
        return bin_success(self._cup_hist)

    def debug_object_pose_world(self) -> np.ndarray:
        """PRIVILEGED object pose [x y z qw qx qy qz] in the sim world. For tests and success checks, never for programs."""
        self._require_raw()
        return self._raw.cup_pose.copy()

    # ------------------------------------------------------------------ control
    def step(self, action: RobotAction) -> StepResult:
        try:
            cmd = self._arm_command(action)
        except ValueError as exc:
            return StepResult(ok=False, error=ApiError(ErrorCode.INVALID_REQUEST, str(exc)))
        target = np.asarray(cmd.target, float)
        grip = self._grip_target if cmd.gripper_position is None else float(cmd.gripper_position)
        return self._advance(target, grip)

    def execute_trajectory(self, trajectory: Trajectory | SynchronizedTrajectory) -> ExecutionResult:
        if isinstance(trajectory, SynchronizedTrajectory):
            return ExecutionResult(ok=False, steps_executed=0, status=ExecutionStatus.UNSUPPORTED,
                                   error=ApiError(ErrorCode.UNSUPPORTED, "the OMX adapter is single-arm; synchronized trajectories are not supported"))
        if not isinstance(trajectory, Trajectory) or trajectory.arm != ARM or trajectory.embodiment != OMX_EMBODIMENT:
            return ExecutionResult(ok=False, steps_executed=0, status=ExecutionStatus.INVALID_REQUEST,
                                   error=ApiError(ErrorCode.INVALID_REQUEST, f"expected an {OMX_EMBODIMENT!r} trajectory for arm {ARM!r}"))
        self._require_raw()
        start_err = float(np.max(np.abs(np.asarray(trajectory.expected_start.joint_positions[ARM], float) - self._raw.q[:5])))
        if start_err > self.start_tolerance_rad:
            return ExecutionResult(ok=False, steps_executed=0, status=ExecutionStatus.STALE_PLAN,
                                   error=ApiError(ErrorCode.STALE_PLAN, "the arm is not where the trajectory was planned from",
                                                  details={"max_joint_error_rad": start_err, "tolerance_rad": self.start_tolerance_rad}))
        W = np.asarray(trajectory.joint_positions, float)
        g = None if trajectory.gripper_positions is None else np.asarray(trajectory.gripper_positions, float)
        fps = self._backend.fps
        n = max(1, int(round((len(W) - 1) * trajectory.dt_s * fps)))           # resample to the 1/fps control period
        t_wp = np.arange(len(W)) * trajectory.dt_s
        executed = 0
        res = None
        for j in range(1, n + 1):
            t = min(j / fps, t_wp[-1])
            q = np.array([np.interp(t, t_wp, W[:, i]) for i in range(W.shape[1])])
            gr = self._grip_target if g is None else float(np.interp(t, t_wp, g))
            res = self._advance(q, gr)
            if not res.ok or res.terminated or res.truncated:
                return self._exec_result(res, executed + (1 if res.ok else 0), W[-1])
            executed += 1
        for _ in range(self.settle_steps):                                      # hold the last waypoint: servo lag and (with offset_correction) the offset estimate converge
            res = self._advance(W[-1], self._grip_target if g is None else float(g[-1]))
            if not res.ok or res.terminated or res.truncated:
                return self._exec_result(res, executed + (1 if res.ok else 0), W[-1])
            executed += 1
        return self._exec_result(res, executed, W[-1])

    def set_gripper(self, position: float, *, arm: str = ARM) -> ExecutionResult:
        if arm != ARM:
            return ExecutionResult(ok=False, steps_executed=0, status=ExecutionStatus.INVALID_REQUEST,
                                   error=ApiError(ErrorCode.INVALID_REQUEST, f"unknown arm {arm!r}"))
        if not 0.0 <= float(position) <= 1.0:
            return ExecutionResult(ok=False, steps_executed=0, status=ExecutionStatus.INVALID_REQUEST,
                                   error=ApiError(ErrorCode.INVALID_REQUEST, "gripper position must be in [0, 1]"))
        self._require_raw()
        start, res, done = self._grip_target, None, 0
        for i in range(1, self.gripper_steps + 1):                              # joints hold their last command while the jaws move
            res = self._advance(self._q_target, start + (float(position) - start) * i / self.gripper_steps)
            if not res.ok or res.terminated or res.truncated:
                return self._exec_result(res, done + (1 if res.ok else 0), self._q_target)
            done += 1
        return self._exec_result(res, done, self._q_target)

    def set_grippers(self, positions: Mapping[str, float]) -> ExecutionResult:
        if set(positions) != {ARM}:
            return ExecutionResult(ok=False, steps_executed=0, status=ExecutionStatus.INVALID_REQUEST,
                                   error=ApiError(ErrorCode.INVALID_REQUEST, f"arms must be exactly {{{ARM!r}}}"))
        return self.set_gripper(positions[ARM])

    # ------------------------------------------------------------------ internals
    def _advance(self, target: np.ndarray, grip: float) -> StepResult:
        self._require_raw()
        clamped = False
        if self.clamp:
            c = np.clip(target, self._lo, self._hi)
            clamped = bool(np.any(c != target)); target = c
        grip = float(np.clip(grip, 0.0, 1.0))
        holding = self.offset_correction and self._q_target is not None and bool(np.max(np.abs(target - self._q_target)) < np.radians(0.3))
        cmd = target + self._bias if self.offset_correction else target
        action = None
        if self.run_observer is not None:
            action = RobotAction({ARM: ArmCommand(mode="joint_position", target=target, gripper_position=grip, embodiment=OMX_EMBODIMENT)})
            self.run_observer.before_step(action)                                 # raises StepLimitReached past the recorder's budget
        raw = self._backend.step(cmd, self.obs_cfg.norm_to_grip_rad(grip))
        self._q_target, self._grip_target = target.copy(), grip
        if holding and raw is not None:
            self._bias = np.clip(self._bias + self.offset_gain * (target - raw.q[:5]), -0.15, 0.15)
        self._steps += 1
        if raw is None:                                                          # the run's step budget is used up
            res = StepResult(ok=True, observation=self.get_observation(), truncated=True,
                             diagnostics={"stale_observation": True, "steps": self._steps, "clamped": clamped})
        else:
            self._ingest(raw)
            res = StepResult(ok=True, observation=self.get_observation(), diagnostics={"k": raw.k, "steps": self._steps, "clamped": clamped})
        if self.run_observer is not None:
            self.run_observer.after_step(action, res)
        return res

    def _ingest(self, raw: RawObs) -> None:
        self._q_prev = None if self._raw is None else self._raw.q[:5].copy()
        self._cup_hist = [] if self._raw is None else self._cup_hist
        self._cup_hist = (self._cup_hist + [raw.cup_pose.copy()])[-30:]
        self._raw = raw
        self._obs_cache = None

    def _exec_result(self, res: StepResult | None, steps: int, goal: np.ndarray) -> ExecutionResult:
        final_err = float(np.max(np.abs(np.asarray(goal, float) - self._raw.q[:5])))
        obs = None if res is None or res.observation is None else res.observation
        if res is not None and not res.ok:
            return ExecutionResult(ok=False, steps_executed=steps, error=res.error, final_observation=obs, final_errors={ARM: final_err})
        if res is not None and (res.truncated or res.terminated):
            err = ApiError(ErrorCode.TRUNCATED if res.truncated else ErrorCode.TERMINATED, "the run ended during execution")
            return ExecutionResult(ok=False, steps_executed=steps, error=err, final_observation=obs, truncated=res.truncated,
                                   terminated=res.terminated, final_errors={ARM: final_err})
        return ExecutionResult(ok=True, steps_executed=steps, status=ExecutionStatus.SUCCESS, final_observation=obs,
                               final_errors={ARM: final_err}, diagnostics=dict(res.diagnostics) if res is not None else {})

    def _arm_command(self, action: RobotAction) -> ArmCommand:
        if set(action.arms) != {ARM} or action.embodiment != OMX_EMBODIMENT:
            raise ValueError(f"expected one {OMX_EMBODIMENT!r} command for arm {ARM!r}")
        return action.arms[ARM]

    def _require_raw(self) -> None:
        if self._raw is None or self._backend is None:
            raise RuntimeError("reset() has not been called")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
