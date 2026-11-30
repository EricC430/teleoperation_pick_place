#!/usr/bin/env python
"""S10 closed loop, policy side: serve a LeRobot policy over TCP to sim/physics_replay.py policy=<host:port>. (2026-11-30)

Runs in the lerobot-gpu container (the Isaac Sim container has no lerobot). Both containers use the host network, so
the sim connects to 127.0.0.1:<port>.

Per control frame the sim sends the simulated joint angles (rad, URDF order joint1-5 + gripper_joint_1) and the two
camera images (uint8 RGB, the size the policy was trained on). This side:
  1. turns the sim angles into the observation.state the real arm would report: the inverse of the mapping that
     scripts/prep_closed_loop_replay.py applies to recordings (touch-pinned link-marker fit: offsets + gravity sag;
     gripper via sim/joint_mapping.py);
  2. runs policy.select_action exactly as lerobot's real rollout does (uint8 -> float /255, CHW, pre/post processors),
     so action chunking (n_action_steps) or temporal ensembling are the policy's own;
  3. maps the action back to sim targets with the same forward mapping (q_action_rad incl. sag, gripper rad).
The servo model (per-joint lag, bias, velocity feed-forward) stays on the sim side, as in the action replay.

Wire format: 4-byte big-endian length + an .npz (allow_pickle=False). Request keys: "cmd" ("reset" | "step"), and for
step "q" (6,), "front-left" (H,W,3) uint8, "wrist" (H,W,3) uint8. Reply: "ok" or action_pos, state_pos, q_action_rad,
grip_rad.

    docker run --network host ... huggingface/lerobot-gpu python scripts/s10_policy_server.py \
      --checkpoint data/train/<run>/checkpoints/100000/pretrained_model --n-action-steps 30
    # temporal ensembling (ACT): --temporal-ensemble-coeff 0.01  (forces n_action_steps = 1)
"""

import argparse
import io
import json
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "sim"), str(REPO)]
import joint_mapping as jm  # noqa: E402
import solve_link_markers as SL  # noqa: E402
import touch_test as TT  # noqa: E402

FL, WR = "observation.images.front-left", "observation.images.wrist"


class Mapping:
    """LeRobot .pos <-> sim radians, the same fit prep_closed_loop_replay.py uses."""

    def __init__(self, fit=REPO / "calibration/2026-10-14_link_marker_fit.json"):
        self.m = TT.FitModel(Path(fit))
        self.k = jm.SCALE_RAD_PER_UNIT["shoulder_lift"]
        self.g = np.array([0, 0, -9.81]) if self.m.g_in_base else self.m.base[:3, :3].T @ np.array([0, 0, -9.81])

    def _tau(self, q):
        return SL.gravity_torques(SL.chain_transforms(q, self.m.chain), self.m.inert, self.g)

    def pos_to_rad(self, pos):   # 6 .pos -> 5 body rad (with sag, = prep qbody) + gripper rad
        q = self.k * np.asarray(pos[:5], float) + self.m.off
        q = q.copy(); q[1:4] += self.m.sag * self._tau(q)
        g = float(jm.lerobot_to_urdf_rad(np.r_[np.zeros(5), pos[5]])[5])
        return q, g

    def rad_to_pos(self, q, g):   # inverse; the sag term depends on the un-sagged angle, solved by fixed point
        q = np.asarray(q, float); q0 = q.copy()
        for _ in range(100):   # converges to < 1e-6 rad (checked against q_body_rad of the 10/16 recordings)
            q1 = q.copy(); q1[1:4] -= self.m.sag * self._tau(q0)
            if np.abs(q1 - q0).max() < 1e-9:
                break
            q0 = q1
        q0 = q1
        pos = (q0 - self.m.off) / self.k
        grip = float(jm.urdf_rad_to_lerobot(np.r_[np.zeros(5), g])[5])
        return np.r_[pos, grip]


def recv_msg(conn):
    hdr = _recv_n(conn, 4)
    if hdr is None:
        return None
    n = struct.unpack(">I", hdr)[0]
    return dict(np.load(io.BytesIO(_recv_n(conn, n)), allow_pickle=False))


def send_msg(conn, **arrays):
    b = io.BytesIO(); np.savez(b, **arrays); data = b.getvalue()
    conn.sendall(struct.pack(">I", len(data)) + data)


def _recv_n(conn, n):
    buf = bytearray()
    while len(buf) < n:
        c = conn.recv(n - len(buf))
        if not c:
            return None
        buf += c
    return bytes(buf)


def load_policy(a):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    ck = Path(a.checkpoint)
    ptype = json.load(open(ck / "config.json"))["type"]
    cfg = PreTrainedConfig.from_pretrained(str(ck))
    if a.temporal_ensemble_coeff is not None:
        cfg.temporal_ensemble_coeff = a.temporal_ensemble_coeff; cfg.n_action_steps = 1
    elif a.n_action_steps is not None:
        cfg.n_action_steps = a.n_action_steps
    policy = get_policy_class(ptype).from_pretrained(str(ck), config=cfg).eval().to(a.device)
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ck))
    print(f"policy {ptype} {ck} n_action_steps={cfg.n_action_steps} temporal_ensemble_coeff={getattr(cfg, 'temporal_ensemble_coeff', None)}", flush=True)
    return policy, pre, post


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--n-action-steps", type=int, default=None)
    p.add_argument("--temporal-ensemble-coeff", type=float, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--task", default="")
    p.add_argument("--once", action="store_true", help="exit after the first client disconnects")
    a = p.parse_args()
    policy, pre, post = load_policy(a)
    mp = Mapping()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port)); srv.listen(1)
    print(f"READY 127.0.0.1:{a.port}", flush=True)
    while True:
        conn, _ = srv.accept(); conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        n, t_inf = 0, 0.0
        while True:
            m = recv_msg(conn)
            if m is None:
                break
            cmd = str(m["cmd"])
            if cmd == "reset":
                policy.reset(); n, t_inf = 0, 0.0
                send_msg(conn, ok=np.array(1)); continue
            q = m["q"]
            state = mp.rad_to_pos(q[:5], q[5]).astype(np.float32)
            obs = {"observation.state": torch.from_numpy(state).unsqueeze(0),
                   FL: torch.from_numpy(m["front-left"]).float().div(255).permute(2, 0, 1).unsqueeze(0).contiguous(),
                   WR: torch.from_numpy(m["wrist"]).float().div(255).permute(2, 0, 1).unsqueeze(0).contiguous(),
                   "task": [a.task]}
            t0 = time.time()
            with torch.no_grad():
                act = post(policy.select_action(pre(obs)))
            t_inf += time.time() - t0; n += 1
            act = act[0].float().cpu().numpy()
            qa, ga = mp.pos_to_rad(act)
            send_msg(conn, action_pos=act, state_pos=state, q_action_rad=qa, grip_rad=np.array(ga))
        print(f"client gone after {n} steps, mean inference {1000 * t_inf / max(n, 1):.1f} ms", flush=True)
        conn.close()
        if a.once:
            break


if __name__ == "__main__":
    main()
