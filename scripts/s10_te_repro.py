#!/usr/bin/env python
"""Step 1a of docs/sim_real_gap_plan.md: reproducibility gate for temporal ensembling (TE). (2026-12-05)

A real closed-loop episode recorded the policy's own output as `action`. Re-running the SAME checkpoint on the
recorded frames + state, whole episode, TE state reset at frame 0, should give nearly the same action.
This is a reproducibility check, not model skill. If it fails, B-A / C-A of the 2x2 cannot be read.

Per frame t: select_action(state[t], front-left[t], wrist[t]) -> a_te[t]; compare to recorded action[t].
Also compare with recorded action[t+k], k = -3..3 (an off-by-k alignment shows up as a minimum at k != 0).
Units: LeRobot .pos, 1 unit = 1.8 deg. Arm = 5 joints, gripper reported separately.
Caveat: the dataset frames are decoded from re-encoded video; the real run saw raw camera frames.

    docker run --rm --gpus all -v $PWD:/w -w /w huggingface/lerobot-gpu python scripts/s10_te_repro.py \
      --checkpoint data/train/<run>/checkpoints/200000/pretrained_model \
      --dataset-root data/huggingface/lerobot/ericc430/<rollout dataset> --coeff -0.01 --out outputs/s10_te_repro/x.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

FL, WR = "observation.images.front-left", "observation.images.wrist"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--coeff", type=float, default=-0.01)
    p.add_argument("--episodes", type=int, nargs="*", default=None, help="default: all")
    p.add_argument("--lag", type=int, default=0, help="feed the images of frame t-LAG with the state of frame t (scale: a stale image)")
    p.add_argument("--sim-render", default=None, help="1b condition B: dir with bottle_ref_cl_epNN_v0/{front-left,wrist}/frame_%%05d.jpg (dr_render of a physics replay that tracks the REAL state); both cameras come from it")
    p.add_argument("--fl-delay", type=int, default=3, help="sim frame t-FL_DELAY is the front-left image of frame t (the closed loop's delay, worklog 2026-11-30)")
    p.add_argument("--wr-delay", type=int, default=1)
    p.add_argument("--close-below", type=float, default=54.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    ck = Path(a.checkpoint)
    ptype = json.load(open(ck / "config.json"))["type"]
    cfg = PreTrainedConfig.from_pretrained(str(ck))
    cfg.temporal_ensemble_coeff = a.coeff
    cfg.n_action_steps = 1
    policy = get_policy_class(ptype).from_pretrained(str(ck), config=cfg).eval().to("cuda")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ck))
    print(f"policy {ptype} {ck} n_action_steps={cfg.n_action_steps} coeff={cfg.temporal_ensemble_coeff}", flush=True)

    repo_id = Path(a.dataset_root).name
    n_eps = LeRobotDataset(repo_id=repo_id, root=a.dataset_root).meta.total_episodes
    eps = a.episodes if a.episodes else list(range(n_eps))
    result = {"checkpoint": str(ck), "coeff": a.coeff, "lag": a.lag, "sim_render": a.sim_render, "episodes": {}}
    for ep in eps:
        ds = LeRobotDataset(repo_id=repo_id, root=a.dataset_root, episodes=[ep])
        T = len(ds)
        policy.reset()
        out, rec = [], []
        items = [ds[i] for i in range(T)] if a.lag else None
        if a.sim_render:
            import numpy as _np
            from PIL import Image as _I
            sd = Path(a.sim_render) / f"bottle_ref_cl_ep{ep:02d}_v0"
            def _jpg(pth):
                return torch.from_numpy(_np.asarray(_I.open(pth).convert("RGB"), dtype=_np.float32) / 255.0).permute(2, 0, 1).contiguous()
        for i in range(T):
            it = ds[i] if items is None else items[i]
            im = it if items is None else items[max(i - a.lag, 0)]
            fl_img, wr_img = im[FL], im[WR]
            if a.sim_render:
                fl_img = _jpg(sd / "front-left" / f"frame_{max(i - a.fl_delay, 0):05d}.jpg")
                wr_img = _jpg(sd / "wrist" / f"frame_{max(i - a.wr_delay, 0):05d}.jpg")
            batch = {"observation.state": it["observation.state"].unsqueeze(0), FL: fl_img.unsqueeze(0),
                     WR: wr_img.unsqueeze(0), "task": [it.get("task", "")]}
            with torch.no_grad():
                act = post(policy.select_action(pre(batch)))
            out.append(act[0].float().cpu().numpy())
            rec.append(it["action"].numpy())
        out, rec = np.stack(out), np.stack(rec)
        closed = np.flatnonzero(rec[:, 5] < a.close_below)
        fc = int(closed[0]) if len(closed) else T
        d = np.abs(out - rec)
        arm = d[:, :5].mean(1)
        shift = {}
        for k in range(-3, 4):
            lo, hi = max(0, -k), min(T, T - k)
            shift[k] = float(np.median(np.abs(out[lo:hi] - rec[lo + k:hi + k])[:, :5].mean(1)))
        def stat(x):
            return {"med": float(np.median(x)), "p90": float(np.percentile(x, 90))} if len(x) else None
        result["episodes"][ep] = {
            "frames": T, "first_close": fc, "arm_all": stat(arm), "arm_approach": stat(arm[:fc]),
            "arm_first30": stat(arm[:30]), "grip": stat(d[:, 5]), "shift_median": shift,
            "best_shift": min(shift, key=shift.get),
        }
        r = result["episodes"][ep]
        print(f"ep{ep:02d} T={T} close@{fc} arm med {r['arm_all']['med']:.2f} p90 {r['arm_all']['p90']:.2f} "
              f"first30 {r['arm_first30']['med']:.2f} grip {r['grip']['med']:.2f} best_shift {r['best_shift']}", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(a.out).with_suffix("").as_posix() + f"_ep{ep:02d}.npz", te=out, rec=rec)
        json.dump(result, open(a.out, "w"), indent=1)
    meds = [v["arm_all"]["med"] for v in result["episodes"].values()]
    print(f"median over episodes of per-episode median arm error: {np.median(meds):.3f} (n={len(meds)})")


if __name__ == "__main__":
    main()
