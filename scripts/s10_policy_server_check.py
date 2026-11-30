#!/usr/bin/env python
"""Plumbing check for the S10 closed loop: does the policy server, fed through the same socket path as the sim, give
exactly what the policy gives when called directly? (2026-11-30)

Sends a REAL episode (dataset images as uint8, observation.state turned into sim radians with the server's own forward
mapping, exactly what the sim side sends) frame by frame, and compares:
  1. state_pos echoed by the server vs the dataset's observation.state (mapping round trip);
  2. the server's action vs the same policy called directly in this process on the same inputs, re-queried every
     n_action_steps frames as select_action does (should agree to float noise);
  3. both vs the recorded action (the real run; not expected to be 0, see s10_offline_policy_compare.py sanity).
Needs the server running with the same checkpoint and --n-action-steps (no temporal ensembling for check 2).

    python scripts/s10_policy_server_check.py --checkpoint <ckpt> --dataset-root /s10/real_ds --episode 0 --n-action-steps 30
"""
import argparse
import io
import json
import socket
import struct
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "scripts")]
from s10_policy_server import Mapping, recv_msg, send_msg  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

FL, WR = "observation.images.front-left", "observation.images.wrist"
p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True); p.add_argument("--dataset-root", required=True)
p.add_argument("--episode", type=int, default=0); p.add_argument("--n-action-steps", type=int, default=30)
p.add_argument("--port", type=int, default=5555); p.add_argument("--frames", type=int, default=0)
a = p.parse_args()

ck = Path(a.checkpoint); cfg = PreTrainedConfig.from_pretrained(str(ck)); cfg.n_action_steps = a.n_action_steps
pol = get_policy_class(json.load(open(ck / "config.json"))["type"]).from_pretrained(str(ck), config=cfg).eval().to("cuda")
pre, post = make_pre_post_processors(pol.config, pretrained_path=str(ck))
ds = LeRobotDataset(repo_id=Path(a.dataset_root).name, root=a.dataset_root, episodes=[a.episode])
mp = Mapping()
s = socket.create_connection(("127.0.0.1", a.port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
send_msg(s, cmd=np.array("reset")); recv_msg(s)
T = a.frames or len(ds); d_state, d_direct, d_rec, d_direct_rec = [], [], [], []
chunk = None
for k in range(T):
    it = ds[k]
    fl = (it[FL].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8); wr = (it[WR].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    st = it["observation.state"].numpy().astype(np.float64)
    q5, g = mp.pos_to_rad(st)
    send_msg(s, cmd=np.array("step"), q=np.r_[q5, g], **{"front-left": fl, "wrist": wr})
    r = recv_msg(s)
    if k % a.n_action_steps == 0:   # direct call, same inputs as the server received
        b = {"observation.state": torch.from_numpy(r["state_pos"]).unsqueeze(0),
             FL: torch.from_numpy(fl).float().div(255).permute(2, 0, 1).unsqueeze(0), WR: torch.from_numpy(wr).float().div(255).permute(2, 0, 1).unsqueeze(0), "task": [""]}
        with torch.no_grad():
            chunk = post(pol.predict_action_chunk(pre(b)))[0].float().cpu().numpy()
    direct = chunk[k % a.n_action_steps]; rec = it["action"].numpy()
    d_state.append(np.abs(r["state_pos"] - st).max()); d_direct.append(np.abs(r["action_pos"] - direct).max())
    d_rec.append(np.abs(r["action_pos"][:5] - rec[:5]).mean()); d_direct_rec.append(np.abs(direct[:5] - rec[:5]).mean())
s.close()
print(f"episode {a.episode}, {T} frames, n_action_steps {a.n_action_steps}")
print(f"1. state round trip, max |server state - dataset state|: {max(d_state):.2e} .pos")
print(f"2. server action vs direct call, max abs diff: {max(d_direct):.2e} .pos")
print(f"3. server action vs recorded action, arm mean abs: median {np.median(d_rec):.2f}, p90 {np.percentile(d_rec, 90):.2f} .pos "
      f"(direct call: median {np.median(d_direct_rec):.2f})")
