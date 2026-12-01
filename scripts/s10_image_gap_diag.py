#!/usr/bin/env python
"""S10: is the sim image too far from the real-image distribution this (real-only) policy was trained on, and is that
what stops the arm? (2026-11-30, EricC430's question after the E-scene closed loop stayed at HOME)

Uses action-replay renders (sim poses follow the real episode, so sim frame t pairs with real frame t) with masks
(dr_render.py save_masks=1: 1 = arm, 2 = object). Two parts:

A. Distribution distance, in the policy's OWN image features: the ACT ResNet-18 backbone (policy.model.backbone,
   layer4, after the policy's image normalization), spatially averaged to 512-d, per camera. Distance of a frame =
   mean cosine distance to its k nearest TRAINING frames. Reference = the real 10/16 closed-loop frames (real, but not
   training data). OOD rate = share of a set's frames beyond the real closed-loop frames' 95th percentile.

B. Effect on the action: per frame, the chunk predicted from the real state with each image condition, compared to the
   chunk from the real images (R). Two numbers: dev = mean |chunk - chunk_R| over the first N steps and the 5 arm
   joints (.pos, 1 unit = 1.8 deg); motion = |chunk[N-1] - state| summed over the arm joints, as a ratio to R's
   (median over the frames where R itself moves > 5 units: < 1 = the policy wants to move less, "freezing").

Image conditions (A and B):
  R            real front-left + real wrist
  S            sim + sim (E scene)
  SF / SW      only front-left / only wrist from sim
  F_fgS_bgR    front-left composite: sim arm + cup (mask dilated by --dilate px) over the REAL background; real wrist
  F_fgR_bgS    front-left composite: REAL pixels inside the sim mask, sim background; real wrist
  W_fgS_bgR, W_fgR_bgS   the same for the wrist, real front-left
  Rjit         real, brightness x0.85 and contrast x1.15 (both cameras; training used no colour jitter, only RandomAffine on front-left)
  Rblur        real, Gaussian blur sigma 1.5 px (both cameras)
  Rlag         real images of frame t-1 (one frame stale)
If the gap is the background, F_fgS_bgR behaves like R and F_fgR_bgS like SF; if it is the arm/cup look or geometry,
the other way round. Rjit / Rblur say how much a modest real-world look change moves features and actions.

    python scripts/s10_image_gap_diag.py --checkpoint <ckpt> --train-root <training dataset> --real-root /s10/real_ds \
        --render-f /s10/render_E_F --render-w /s10/render_E_W --episodes 0 5 12 --out outputs/s10_image_gap/E.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

FL, WR = "observation.images.front-left", "observation.images.wrist"
CAMS = {"F": ("front-left", FL), "W": ("wrist", WR)}


def to_t(img_u8):   # HWC uint8 RGB -> CHW float
    return torch.from_numpy(img_u8).float().div(255).permute(2, 0, 1).contiguous()


def to_u8(t):
    return (t.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True); p.add_argument("--train-root", required=True); p.add_argument("--real-root", required=True)
    p.add_argument("--render-f", required=True); p.add_argument("--render-w", required=True)
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--n-train", type=int, default=1500); p.add_argument("--k", type=int, default=10)
    p.add_argument("--n-action-steps", type=int, default=30); p.add_argument("--dilate", type=int, default=6)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ck = Path(a.checkpoint); cfg = PreTrainedConfig.from_pretrained(str(ck))
    pol = get_policy_class(json.load(open(ck / "config.json"))["type"]).from_pretrained(str(ck), config=cfg).eval().to("cuda")
    pre, post = make_pre_post_processors(pol.config, pretrained_path=str(ck))
    N = a.n_action_steps

    def feats(fl, wr, state):   # pooled backbone features of both cameras, after the policy's own normalization
        b = pre({"observation.state": torch.as_tensor(state, dtype=torch.float32)[None], FL: fl[None], WR: wr[None], "task": [""]})
        with torch.no_grad():
            return {c: pol.model.backbone(b[key])["feature_map"].mean((2, 3))[0].float().cpu().numpy() for c, (_, key) in CAMS.items()}, b

    def chunk_from(b):
        with torch.no_grad():
            return post(pol.predict_action_chunk(b))[0, :N].float().cpu().numpy()

    # ---- training features
    tr = LeRobotDataset(repo_id=Path(a.train_root).name, root=a.train_root)
    idx = np.linspace(0, len(tr) - 1, a.n_train).round().astype(int)
    TF = {"F": [], "W": []}
    for n_, i in enumerate(idx):
        it = tr[int(i)]; f, _ = feats(it[FL], it[WR], it["observation.state"])
        for c in TF:
            TF[c].append(f[c])
        if n_ % 300 == 0:
            print(f"train features {n_}/{len(idx)}", flush=True)
    TFn = {c: torch.from_numpy(np.stack(v)).cuda() for c, v in TF.items()}
    TFn = {c: v / v.norm(dim=1, keepdim=True) for c, v in TFn.items()}

    def knn(c, f):
        x = torch.from_numpy(f).cuda(); x = x / x.norm()
        return float((1 - TFn[c] @ x).topk(a.k, largest=False).values.mean())

    jit = lambda t: ((t * 0.85 - 0.5) * 1.15 + 0.5).clamp(0, 1)   # noqa: E731
    blur = lambda t: to_t(cv2.GaussianBlur(to_u8(t), (0, 0), 1.5))   # noqa: E731
    CONDS = ["R", "S", "SF", "SW", "F_fgS_bgR", "F_fgR_bgS", "W_fgS_bgR", "W_fgR_bgS", "Rjit", "Rblur", "Rlag"]
    dist = {c: {k: [] for k in CONDS} for c in CAMS}
    res = {k: {"dev": [], "motion": [], "motion_R": [], "ep": [], "t": [], "approach": [], "err_rec": []} for k in CONDS}
    ker = np.ones((2 * a.dilate + 1, 2 * a.dilate + 1), np.uint8)
    for ep in a.episodes:
        ds = LeRobotDataset(repo_id=Path(a.real_root).name, root=a.real_root, episodes=[ep])
        tag = f"cup_ref_cl_ep{ep:02d}_v0"
        act = np.stack([ds[i]["action"].numpy() for i in range(len(ds))]); closed = np.flatnonzero(act[:, 5] < 54.0)
        first_close = int(closed[0]) if len(closed) else len(ds)
        frames = sorted(int(f.stem.split("_")[1]) for f in (Path(a.render_f) / tag / "front-left").glob("frame_*.jpg"))
        prev = None
        for t in frames:
            if t >= len(ds):
                continue
            it = ds[t]; st = it["observation.state"]; R = {"F": it[FL], "W": it[WR]}
            S, M = {}, {}
            for c, (name, _) in CAMS.items():
                root = Path(a.render_f if c == "F" else a.render_w) / tag
                S[c] = to_t(cv2.cvtColor(cv2.imread(str(root / name / f"frame_{t:05d}.jpg")), cv2.COLOR_BGR2RGB))
                m = cv2.imread(str(root / f"{name}_mask" / f"frame_{t:05d}.png"), cv2.IMREAD_GRAYSCALE)
                M[c] = torch.from_numpy(cv2.dilate((m > 0).astype(np.uint8), ker) > 0)[None].float()
            comp = lambda c, fg, bg: fg * M[c] + bg * (1 - M[c])   # noqa: E731
            pr = prev if prev is not None else R
            imgs = {"R": (R["F"], R["W"]), "S": (S["F"], S["W"]), "SF": (S["F"], R["W"]), "SW": (R["F"], S["W"]),
                    "F_fgS_bgR": (comp("F", S["F"], R["F"]), R["W"]), "F_fgR_bgS": (comp("F", R["F"], S["F"]), R["W"]),
                    "W_fgS_bgR": (R["F"], comp("W", S["W"], R["W"])), "W_fgR_bgS": (R["F"], comp("W", R["W"], S["W"])),
                    "Rjit": (jit(R["F"]), jit(R["W"])), "Rblur": (blur(R["F"]), blur(R["W"])), "Rlag": (pr["F"], pr["W"])}
            ch = {}
            for k, (f_, w_) in imgs.items():
                fe, b = feats(f_, w_, st)
                for c in CAMS:
                    dist[c][k].append(knn(c, fe[c]))
                ch[k] = chunk_from(b)
            s5 = st.numpy()[:5]; mR = float(np.abs(ch["R"][N - 1, :5] - s5).sum())
            for k in CONDS:
                res[k]["dev"].append(float(np.abs(ch[k][:, :5] - ch["R"][:, :5]).mean()))
                res[k]["motion"].append(float(np.abs(ch[k][N - 1, :5] - s5).sum())); res[k]["motion_R"].append(mR)
                res[k]["ep"].append(ep); res[k]["t"].append(t); res[k]["approach"].append(t < first_close)
                nrec = min(N, len(act) - t)   # error vs what the real robot actually did over the next N frames (arm joints, .pos)
                res[k]["err_rec"].append(float(np.abs(ch[k][:nrec, :5] - act[t:t + nrec, :5]).mean()))
            prev = R
        print(f"ep{ep:02d} {len(frames)} frames", flush=True)

    ref = {c: np.percentile(dist[c]["R"], 95) for c in CAMS}
    summary = {}
    for k in CONDS:
        d = np.array(res[k]["dev"]); mo = np.array(res[k]["motion"]); mR = np.array(res[k]["motion_R"]); ap = np.array(res[k]["approach"])
        mv = mR > 5
        tt = np.array(res[k]["t"]); er = np.array(res[k]["err_rec"]); late = tt >= N   # chunks after the first 30 frames: real images reproduce the recorded actions there (~1)
        summary[k] = {"err_rec_med_after_first_chunk": float(np.median(er[late])), "err_rec_p90_after_first_chunk": float(np.percentile(er[late], 90)),
                      "err_rec_med_first_chunk": float(np.median(er[~late])),
                      "feat_dist_med_F": float(np.median(dist["F"][k])), "feat_ood_F": float(np.mean(np.array(dist["F"][k]) > ref["F"])),
                      "feat_dist_med_W": float(np.median(dist["W"][k])), "feat_ood_W": float(np.mean(np.array(dist["W"][k]) > ref["W"])),
                      "dev_med": float(np.median(d)), "dev_med_approach": float(np.median(d[ap])) if ap.any() else None,
                      "motion_ratio_med": float(np.median(mo[mv] / mR[mv])) if mv.any() else None, "n": int(len(d))}
    print(f"reference: real closed-loop feature distance p95  F {ref['F']:.4f}  W {ref['W']:.4f}   (k={a.k}, {len(idx)} training frames)")
    print("err_rec = |predicted chunk - recorded real actions| over the next 30 frames (.pos). R = reproduction floor; the first 30 frames of an episode are reported apart because real images do NOT reproduce them")
    print(f"{'condition':11s} {'err first':>9s} {'err after':>9s} {'p90 after':>9s} {'x R':>5s}")
    for k, v in summary.items():
        print(f"{k:11s} {v['err_rec_med_first_chunk']:9.2f} {v['err_rec_med_after_first_chunk']:9.2f} {v['err_rec_p90_after_first_chunk']:9.2f} {v['err_rec_med_after_first_chunk'] / summary['R']['err_rec_med_after_first_chunk']:5.1f}")
    print(f"{'condition':11s} {'F dist':>7s} {'F OOD':>6s} {'W dist':>7s} {'W OOD':>6s} {'dev':>6s} {'dev appr':>8s} {'motion':>7s}")
    for k, v in summary.items():
        print(f"{k:11s} {v['feat_dist_med_F']:7.4f} {v['feat_ood_F']:6.2f} {v['feat_dist_med_W']:7.4f} {v['feat_ood_W']:6.2f} "
              f"{v['dev_med']:6.2f} {v['dev_med_approach'] if v['dev_med_approach'] is not None else float('nan'):8.2f} {v['motion_ratio_med'] or float('nan'):7.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"args": vars(a), "reference_p95": ref, "summary": summary, "per_frame": res,
               "feat_dist": {c: v for c, v in dist.items()}}, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
