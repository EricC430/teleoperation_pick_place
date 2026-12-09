"""Launch and drive the Isaac side of the closed loop: sim/dr_render.py (serve) + sim/physics_replay.py (policy=<this process>).

Control inversion (decided 2026-12-10, "B1"): physics_replay.py owns the loop and, once per 15 fps frame, sends its observation to
whoever answers on ``policy=<host:port>`` and waits for the action. Here the ASPIRE adapter is that peer: ``step()`` sends the
action as the reply to the pending request, then blocks until physics asks again, and returns that next observation. The
calibrated servo model (act_lag / act_bias / grip_lag / vel_ff), the image delays and the render server are reused unchanged.

Frame k of the loop: obs_k arrives (images delayed by fl_img_delay / wr_img_delay frames, as on the real arm) -> reply action_k ->
physics advances one 1/15 s frame -> obs_{k+1}. The observation after the LAST action of a run is never produced (the loop ends).
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import protocol

REPO = Path(__file__).resolve().parents[1]
# the placements of the 36 S10 closed-loop episodes (meas_bottle/cl_ep00..35): the range the sim and the real arm were driven over
EMPIRICAL_R_M = (0.130, 0.376)
EMPIRICAL_THETA_DEG = (-64.0, 65.0)


@dataclass
class SimConfig:
    # --- where things are (the Isaac container sees host_vol as guest_vol) ---
    container: str = "isaac-lab"
    host_vol: Path = Path.home() / "isaaclab_volume"
    guest_vol: str = "/workspace/test_isaaclab"
    dr_config: str = "dr_config_depth.json"            # in <repo>/sim; mirrored to omx_repo/sim. Newest extrinsics + save_depth.
    template_ep: str = "s10_action_track/meas_bottle/cl_ep00"          # under host_vol: frame-0 state + fps of the episode stub
    fit_candidate: str = "s10_action_track/meas_bottle/fit_candidate.json"
    object_usd: str = "dr/bdemo_v3_20261121_normal_A1/objects/bottle_ref.usd"
    object_id: str = "bottle_ref"
    kit_args: str | None = "--/persistent/rtx/modes/rt2/enabled=true"   # what the depth was validated with; None = S10's plain renderer
    # --- ports (host network): must differ from a running S10 policy server (5555) / render server (5600) ---
    port: int = 5571
    render_port: int = 5601
    # --- run length and timeouts ---
    max_steps: int = 600                                # control steps (15 fps) before the run is truncated
    startup_timeout_s: float = 900.0
    step_timeout_s: float = 900.0
    stop_timeout_s: float = 180.0
    # --- realism switches (defaults = the S10 closed loop, which matches the real arm) ---
    fl_img_delay: int = 3                               # frames the front-left image lags the joint reading; 0 = no delay
    wr_img_delay: int = 1                               # same for the wrist camera
    act_lag: str = "1.66,2.07,1.19,2.39,2.16"           # servo model per joint (frames); "0" = ideal
    act_bias_deg: str = "-0.11,2.02,0.64,2.72,0.03"     # stable action->state offset measured on the real arm; "0,0,0,0,0" = ideal
    grip_lag: float = 1.25
    vel_ff: int = 1
    start_ramp_steps: int = 300
    extra_physics_args: list = field(default_factory=list)

    def ideal_servo(self) -> "SimConfig":
        """No lag, no bias, no velocity feed-forward: the arm tracks its command (use to separate planner errors from servo errors)."""
        self.act_lag, self.act_bias_deg, self.grip_lag, self.vel_ff = "0", "0,0,0,0,0", 0.0, 0
        return self

    def no_image_delay(self) -> "SimConfig":
        self.fl_img_delay = self.wr_img_delay = 0
        return self

    def guest(self, host_path: Path) -> str:
        return str(host_path).replace(str(self.host_vol), self.guest_vol, 1)


def sample_object_xy(seed: int) -> tuple[float, float]:
    """Seeded placement inside the polar range of the 36 recorded S10 placements (NOT the experiment spec's sector)."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(*EMPIRICAL_R_M)
    th = np.radians(rng.uniform(*EMPIRICAL_THETA_DEG))
    return float(r * np.cos(th)), float(r * np.sin(th))


@dataclass
class RawObs:
    k: int
    q: np.ndarray                 # (6,) joint1..5 + gripper_joint_1, sim radians, current frame
    images: dict                  # cam -> uint8 RGB (delayed like the real camera)
    depth_mm: dict                # cam -> uint16 mm (same delay)
    link_poses_now: np.ndarray    # (10, 7) current frame
    link_poses_img: dict          # cam -> (10, 7) at the time of that camera's image
    cup_pose: np.ndarray          # (7,) PRIVILEGED (object pose); never forward to a generated program

    @classmethod
    def from_msg(cls, m: dict) -> "RawObs":
        return cls(
            k=int(m["k"]), q=np.asarray(m["q"], float),
            images={"front-left": m["front-left"], "wrist": m["wrist"]},
            depth_mm={"front-left": m["front-left_depth_mm"], "wrist": m["wrist_depth_mm"]},
            link_poses_now=np.asarray(m["link_poses"], float),
            link_poses_img={"front-left": np.asarray(m["link_poses_fl"], float), "wrist": np.asarray(m["link_poses_wr"], float)},
            cup_pose=np.asarray(m["cup_pose"], float),
        )


class SimBackend:
    def __init__(self, cfg: SimConfig | None = None):
        self.cfg = cfg or SimConfig()
        self.run_id: str | None = None
        self.run_dir: Path | None = None
        self.fps: float = 15.0
        self._srv: socket.socket | None = None
        self._conn: socket.socket | None = None
        self._phys: subprocess.Popen | None = None
        self._pending = False          # an observation was received and not answered yet
        self.ended = False
        self.manifest_params: dict | None = None

    # ------------------------------------------------------------------ launch
    def _docker(self, *args, **kw):
        return subprocess.run(["docker", "exec", self.cfg.container, *args], capture_output=True, text=True, **kw)

    def _sync(self) -> dict:
        """Mirror what s10_cl_rerun.sh does: sim/*.py -> omx_sim, the scene/config jsons + calibration -> omx_repo."""
        c = self.cfg
        sim_dir = c.host_vol / "omx_sim"
        for p in (REPO / "sim").glob("*.py"):
            if not (sim_dir / p.name).exists() or (sim_dir / p.name).read_bytes() != p.read_bytes():
                shutil.copy(p, sim_dir / p.name)
        mir = c.host_vol / "omx_repo"
        (mir / "sim").mkdir(parents=True, exist_ok=True)
        cfg_json = json.loads((REPO / "sim" / c.dr_config).read_text())
        files = [REPO / "sim" / c.dr_config]
        scene = cfg_json["render"].get("override_file")
        if scene:
            files.append(REPO / "sim" / Path(scene).name)
        cams = cfg_json["cameras"]
        for key in ("front_left_intr", "front_left_ext", "wrist_intr", "wrist_ext"):
            files.append(REPO / cams[key])
        for p in files:
            dst = mir / p.relative_to(REPO)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or dst.read_bytes() != p.read_bytes():
                shutil.copy(p, dst)
        return cfg_json

    def _make_episode(self, ep_dir: Path, xy, length: int) -> None:
        src = self.cfg.host_vol / self.cfg.template_ep
        E = json.loads((src / "episode.json").read_text())
        G = json.loads((src / "gripper.json").read_text())
        self.fps = float(E["fps"])
        for key in ("state", "action", "q_body_rad", "q_action_rad", "q_action_nosag_rad"):
            E[key] = [E[key][0]] * length            # only frame 0 matters in a closed loop; the length sets nothing but N
        for key in G:
            G[key] = [G[key][0]] * length
        E["cup_xy_m"] = [float(xy[0]), float(xy[1])]
        E.update(placement="aspire", outcome="n/a", episode=0, dataset="aspire_omx")
        ep_dir.mkdir(parents=True)
        (ep_dir / "episode.json").write_text(json.dumps(E))
        (ep_dir / "gripper.json").write_text(json.dumps(G))

    def start(self, xy) -> RawObs:
        """Launch render server + physics, wait for the first observation (frame 0)."""
        c = self.cfg
        for port in (c.port, c.render_port):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    raise RuntimeError(f"port {port} is already in use (a running S10 run or an earlier session?)")
        cfg_json = self._sync()
        self.run_id = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        self.run_dir = c.host_vol / "aspire_omx_runs" / self.run_id
        (self.run_dir / "logs").mkdir(parents=True)
        self._make_episode(self.run_dir / "ep", xy, c.max_steps + 2)
        self._srv = socket.socket(); self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", c.port)); self._srv.listen(1); self._srv.settimeout(c.startup_timeout_s)

        V, R = c.guest_vol, f"{c.guest_vol}/omx_repo"
        gd = lambda name: c.guest(self.run_dir / name)  # noqa: E731
        usd = f"{V}/{c.object_usd}"
        cams = cfg_json["cameras"]
        scene = cfg_json["render"].get("override_file")
        render_cmd = (f"cd /tmp && OMX_REPO={R} /isaac-sim/python.sh {V}/omx_sim/dr_render.py config={R}/sim/{c.dr_config} ep={gd('ep')} "
                      f"log={gd('phys')}/init_log.json object={usd} object_id={c.object_id} variants=0 out={gd('render')} serve={c.render_port} save_depth=1"
                      + (f" override_file={R}/sim/{Path(scene).name}" if scene else "") + (f" kit_args={c.kit_args}" if c.kit_args else "")
                      + f" > {gd('logs')}/render.log 2>&1")
        phys_args = [
            f"ep={gd('ep')}", "cand=fit", f"cands={V}/{c.fit_candidate}", f"intr={R}/{cams['front_left_intr']}", f"ext={R}/{cams['front_left_ext']}",
            f"wrist_intr={R}/{cams['wrist_intr']}", f"wrist_ext={R}/{cams['wrist_ext']}", "wrist_near_m=0.0002", "selfcol=1", "finger_coll=sdf",
            "finger_links=link0,link1,link2,link3,link4,link5,link6,link7", "phys_hz=480", f"cup_asset={usd}", "pose_log=1", "config_report=none",
            f"vel_ff={c.vel_ff}", f"grip_lag={c.grip_lag}", f"act_lag={c.act_lag}", f"act_bias_deg={c.act_bias_deg}", f"start_ramp_steps={c.start_ramp_steps}",
            f"policy=127.0.0.1:{c.port}", f"render_port={c.render_port}", "fwd_obs=1", f"fl_img_delay={c.fl_img_delay}", f"wr_img_delay={c.wr_img_delay}",
            f"max_frames={c.max_steps + 1}", f"out={gd('phys')}", *c.extra_physics_args,
        ]
        phys_cmd = f"cd /tmp && OMX_REPO={R} PYTHONUNBUFFERED=1 /isaac-sim/python.sh {V}/omx_sim/physics_replay.py " + " ".join(phys_args) + f" > {gd('logs')}/physics.log 2>&1"
        subprocess.run(["docker", "exec", "-d", c.container, "bash", "-c", render_cmd], check=True)
        self._phys = subprocess.Popen(["docker", "exec", c.container, "bash", "-c", phys_cmd])
        try:
            self._conn, _ = self._srv.accept()
        except socket.timeout as exc:
            self.stop(force=True)
            raise TimeoutError(f"physics did not connect within {c.startup_timeout_s:.0f} s; see {self.run_dir}/logs") from exc
        self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._conn.settimeout(c.step_timeout_s)
        hello = protocol.recv(self._conn)
        if hello is None or str(hello.get("cmd")) != "reset":
            self.stop(force=True)
            raise RuntimeError(f"unexpected first message from physics: {None if hello is None else list(hello)}")
        protocol.send(self._conn, ok=np.array(1))
        msg = protocol.recv(self._conn)
        if msg is None or str(msg.get("cmd")) != "step":
            self.stop(force=True)
            raise RuntimeError("physics closed the connection before frame 0; see " + str(self.run_dir / "logs/physics.log"))
        self._pending = True
        m = next((self.run_dir / "render").glob("*/manifest.json"), None)       # written by the render server before RENDER READY
        self.manifest_params = json.loads(m.read_text())["dr"]["params"] if m else None
        return RawObs.from_msg(msg)

    # ------------------------------------------------------------------ control
    def step(self, q_action_rad, grip_rad: float) -> RawObs | None:
        """Answer the pending request with this action; return the next observation, or None when the run is over."""
        if not self._pending:
            return None
        protocol.send(self._conn, q_action_rad=np.asarray(q_action_rad, float), grip_rad=np.float64(grip_rad),
                      state_pos=np.zeros(6), action_pos=np.zeros(6))      # *_pos are the real-unit logs of the S10 policy; not provided here
        self._pending = False
        msg = protocol.recv(self._conn)
        if msg is None:
            self.ended = True
            return None
        self._pending = True
        return RawObs.from_msg(msg)

    # ------------------------------------------------------------------ shutdown
    def _container_pids(self, *needles: str) -> list[str]:
        out = self._docker("ps", "-eo", "pid,args").stdout.splitlines()       # filter here, not pkill -f (it would match its own shell)
        return [ln.split()[0] for ln in out if all(n in ln for n in needles) and "ps -eo" not in ln]

    def stop(self, force: bool = False) -> None:
        """Ask physics to finish (it then writes physics_log.json), stop the render server, release the sockets. Idempotent."""
        try:
            if self._conn is not None and self._pending and not force:
                protocol.send(self._conn, stop=np.array(1))
                self._pending = False
        except OSError:
            pass
        if self._phys is not None:
            try:
                self._phys.wait(timeout=0 if force else self.cfg.stop_timeout_s)
            except subprocess.TimeoutExpired:
                for pid in self._container_pids("physics_replay.py", f"policy=127.0.0.1:{self.cfg.port}"):
                    self._docker("kill", pid)
            self._phys = None
        for pid in self._container_pids("dr_render.py", f"serve={self.cfg.render_port}"):
            self._docker("kill", pid)
        for s in (self._conn, self._srv):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._conn = self._srv = None
        self._pending = False
        self.ended = True
