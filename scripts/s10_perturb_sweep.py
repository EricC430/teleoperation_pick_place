#!/usr/bin/env python
"""Step 2 of docs/sim_real_gap_plan.md: perturbation calibration curve. (2026-12-06)
Real images + real state (condition A) with one synthetic perturbation, whole-episode TE (reset per episode),
error vs the recorded executed action. Gives 'which perturbation size reproduces the B error (sim image)'.
Perturbations act on [0,1] CxHxW tensors. --cams: fl, wr or both.
"""
import argparse, json, math
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

FL, WR = "observation.images.front-left", "observation.images.wrist"

def blur(x, s):
    r = int(math.ceil(3 * s)); t = torch.arange(-r, r + 1, dtype=x.dtype); k = torch.exp(-t ** 2 / (2 * s * s)); k /= k.sum()
    y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    return y[0]

def shift(x, px):
    return torch.roll(x, shifts=(0, int(px)), dims=(1, 2))  # horizontal translate (wraps; small px)

def apply(x, kind, v, g):
    if kind == "none": return x
    if kind == "blur": return blur(x, v)
    if kind == "bright": return (x * v).clamp(0, 1)
    if kind == "contrast": return ((x - x.mean()) * v + x.mean()).clamp(0, 1)
    if kind == "warm": return (x * torch.tensor([1 + v, 1, 1 - v]).view(3, 1, 1)).clamp(0, 1)
    if kind == "noise": return (x + v * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if kind == "shift": return shift(x, v)
    raise ValueError(kind)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True); p.add_argument("--dataset-root", required=True)
    p.add_argument("--coeff", type=float, default=-0.01)
    p.add_argument("--episodes", type=int, nargs="*", required=True)
    p.add_argument("--spec", nargs="+", required=True, help="kind:value:cams e.g. blur:2:both none::both")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ck = Path(a.checkpoint); cfg = PreTrainedConfig.from_pretrained(str(ck))
    cfg.temporal_ensemble_coeff = a.coeff; cfg.n_action_steps = 1
    policy = get_policy_class(json.load(open(ck / "config.json"))["type"]).from_pretrained(str(ck), config=cfg).eval().to("cuda")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ck))
    repo = Path(a.dataset_root).name
    data = {ep: LeRobotDataset(repo_id=repo, root=a.dataset_root, episodes=[ep]) for ep in a.episodes}
    res = {}
    for spec in a.spec:
        kind, v, cams = spec.split(":"); v = float(v) if v else 0.0
        meds = []
        for ep in a.episodes:
            ds = data[ep]; g = torch.Generator().manual_seed(ep); policy.reset(); out, rec = [], []
            for i in range(len(ds)):
                it = ds[i]; fl, wr = it[FL], it[WR]
                if cams in ("both", "fl"): fl = apply(fl, kind, v, g)
                if cams in ("both", "wr"): wr = apply(wr, kind, v, g)
                b = {"observation.state": it["observation.state"].unsqueeze(0), FL: fl.unsqueeze(0), WR: wr.unsqueeze(0), "task": [it.get("task", "")]}
                with torch.no_grad(): out.append(post(policy.select_action(pre(b)))[0].float().cpu().numpy())
                rec.append(it["action"].numpy())
            d = np.abs(np.stack(out) - np.stack(rec))
            meds.append(float(np.median(d[:, :5].mean(1))))
        res[spec] = {"per_ep": dict(zip(map(str, a.episodes), meds)), "median": float(np.median(meds))}
        print(f"{spec:22s} median of per-ep median arm err {np.median(meds):.2f}  (eps {a.episodes})", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
