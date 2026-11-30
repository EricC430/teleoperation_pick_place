#!/usr/bin/env python
"""S10 offline check: does the policy act the same on sim images as on real images? (2026-11-30)

For every frame t of a real closed-loop episode, the ACT policy predicts an action chunk from the REAL
observation.state at t plus two camera images. The image pair is swapped per condition:

  R      real front-left + real wrist            (reference)
  S      sim  front-left + sim  wrist
  SF     sim  front-left + real wrist            (which camera carries the gap)
  SW     real front-left + sim  wrist
  Rlag   real images from frame t-1, state at t  (scale: a one-frame-stale image)
  FLblk  black front-left + real wrist           (the training-time dropout input)

Metric per frame: mean |chunk_cond - chunk_R| over the first N executed steps (N = --n-action-steps, the 10/16
run used 30) and over the five arm joints, in LeRobot .pos units (1 unit = 1.8 deg, sim/joint_mapping.py), gripper separately.
"approach" = frames before the first gripper close in the recorded action (gripper < 54, same rule as
train_fl_dropout.py).

Sanity: at chunk starts s = 0, N, 2N, ... condition R is compared against the RECORDED actions s..s+N-1, which the
real robot executed from the same model. Close to 0 means the inputs and pre-processing match the real run.

Sim frames come from dr_render.py output (frame_%05d.jpg, already delayed per camera to match the real video).

    docker run ... huggingface/lerobot-gpu python scripts/s10_offline_policy_compare.py \
      --checkpoint data/train/<run>/checkpoints/100000/pretrained_model --dataset-root /s10/real_ds \
      --render-f /s10/render_T_F --render-w /s10/render_T_W --episodes 0 5 12 --out outputs/s10_offline/T.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

FL, WR = "observation.images.front-left", "observation.images.wrist"
CONDS = ["R", "S", "SF", "SW", "Rlag", "FLblk"]


def load_jpg(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).contiguous()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--render-f", required=True, help="dir with cup_ref_cl_epNN_v0/front-left/")
    p.add_argument("--render-w", required=True, help="dir with cup_ref_cl_epNN_v0/wrist/")
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--n-action-steps", type=int, default=30)
    p.add_argument("--close-below", type=float, default=54.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    ck = Path(a.checkpoint)
    ptype = json.load(open(ck / "config.json"))["type"]
    cfg = PreTrainedConfig.from_pretrained(str(ck))
    policy = get_policy_class(ptype).from_pretrained(str(ck), config=cfg).eval().to("cuda")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ck))
    N = a.n_action_steps
    repo_id = Path(a.dataset_root).name

    def chunk(state, fl, wr, task):
        batch = {"observation.state": state.unsqueeze(0), FL: fl.unsqueeze(0), WR: wr.unsqueeze(0), "task": [task]}
        with torch.no_grad():
            b = pre(batch)
            c = policy.predict_action_chunk(b)[:, :N]           # (1, N, 6) normalized
            c = post(c)
        return c[0].float().cpu().numpy()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    result = {"checkpoint": str(ck), "n_action_steps": N, "conds": CONDS, "episodes": {}}
    for ep in args_eps(a):
        ds = LeRobotDataset(repo_id=repo_id, root=a.dataset_root, episodes=[ep])
        T = len(ds)
        tag = f"cup_ref_cl_ep{ep:02d}_v0"
        man = json.load(open(Path(a.render_f) / tag / "manifest.json"))
        assert man["source_episode_id"] == ep, (tag, man["source_episode_id"])
        items = [ds[i] for i in range(T)]
        act = np.stack([it["action"].numpy() for it in items])
        closed = np.flatnonzero(act[:, 5] < a.close_below)
        first_close = int(closed[0]) if len(closed) else T
        diffs = {c: [] for c in CONDS if c != "R"}
        sanity = []
        chunks = {c: [] for c in CONDS}
        for t in range(T):
            it = items[t]
            st, task = it["observation.state"], it.get("task", "")
            sf = load_jpg(Path(a.render_f) / tag / "front-left" / f"frame_{t:05d}.jpg")
            sw = load_jpg(Path(a.render_w) / tag / "wrist" / f"frame_{t:05d}.jpg")
            rf, rw = it[FL], it[WR]
            prev = items[max(t - 1, 0)]
            ch = {
                "R": chunk(st, rf, rw, task),
                "S": chunk(st, sf, sw, task),
                "SF": chunk(st, sf, rw, task),
                "SW": chunk(st, rf, sw, task),
                "Rlag": chunk(st, prev[FL], prev[WR], task),
                "FLblk": chunk(st, torch.zeros_like(rf), rw, task),
            }
            for c in CONDS:
                chunks[c].append(ch[c])
            for c in diffs:
                d = np.abs(ch[c] - ch["R"]).mean(axis=0)          # per joint, over the N steps
                diffs[c].append([float(d[:5].mean()), float(d[5])])
            if t % N == 0:
                n = min(N, T - t)
                d = np.abs(ch["R"][:n] - act[t:t + n]).mean(axis=0)
                sanity.append({"t": t, "arm": float(d[:5].mean()), "grip": float(d[5])})
        summ = {}
        for c, v in diffs.items():
            v = np.array(v)
            appr = v[:first_close] if first_close > 0 else v[:0]
            summ[c] = {
                "arm_med_all": float(np.median(v[:, 0])), "arm_p90_all": float(np.percentile(v[:, 0], 90)),
                "arm_med_approach": float(np.median(appr[:, 0])) if len(appr) else None,
                "grip_med_all": float(np.median(v[:, 1])),
            }
        np.savez_compressed(Path(a.out).with_suffix("") .as_posix() + f"_ep{ep:02d}_chunks.npz",
                            recorded_action=act, **{c: np.stack(v) for c, v in chunks.items()})
        result["episodes"][ep] = {
            "frames": T, "first_close": first_close, "summary": summ,
            "sanity_R_vs_recorded": sanity, "per_frame": {c: v for c, v in diffs.items()},
        }
        line = " ".join(f"{c} {summ[c]['arm_med_all']:.2f}/{summ[c]['arm_med_approach'] or float('nan'):.2f}" for c in summ)
        san = np.median([s["arm"] for s in sanity])
        print(f"ep{ep:02d} T={T} close@{first_close} sanity(R vs rec) {san:.2f} | arm med all/approach: {line}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(a.out, "w"))
    print("wrote", a.out)


def args_eps(a):
    return a.episodes


if __name__ == "__main__":
    main()
