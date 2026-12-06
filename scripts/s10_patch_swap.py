#!/usr/bin/env python
"""Step 2b: local patch swap between real and sim images (real state throughout). (2026-12-06)
Which part of the sim image carries the B error? Each spec composes the images fed to the model per frame:
  A / B           all real / all sim (sim frames delayed fl 3, wr 1 as in 1b-B)
  fl_sim, wr_sim  only that camera from sim
  box_sim         real, with the front-left bottle box (fl_visibility bbox +margin) taken from sim
  box_real        sim (B), with the front-left bottle box taken from real
  top_sim, bot_sim, left_sim, right_sim   front-left halves taken from sim (wrist real)
The bbox is the projected nominal-placement standing cylinder (s10_fl_visibility.py), valid only when inside_frac>=0.9.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np, torch
from PIL import Image
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

FL, WR = "observation.images.front-left", "observation.images.wrist"
H, W = 480, 848

def jpg(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()

def region(spec, bbox, margin):
    m = torch.zeros(1, H, W)
    if spec in ("box_sim", "box_real"):
        u0, v0, u1, v1 = bbox; u0, v0 = max(int(u0 - margin), 0), max(int(v0 - margin), 0); u1, v1 = min(int(u1 + margin), W), min(int(v1 + margin), H)
        m[:, v0:v1, u0:u1] = 1
    elif spec == "top_sim": m[:, :H // 2] = 1
    elif spec == "bot_sim": m[:, H // 2:] = 1
    elif spec == "left_sim": m[:, :, :W // 2] = 1
    elif spec == "right_sim": m[:, :, W // 2:] = 1
    return m

def compose(spec, real_fl, real_wr, sim_fl, sim_wr, m):
    if spec == "A": return real_fl, real_wr
    if spec == "B": return sim_fl, sim_wr
    if spec == "fl_sim": return sim_fl, real_wr
    if spec == "wr_sim": return real_fl, sim_wr
    if spec == "box_sim": return real_fl * (1 - m) + sim_fl * m, real_wr
    if spec == "box_real": return sim_fl * (1 - m) + real_fl * m, sim_wr
    return real_fl * (1 - m) + sim_fl * m, real_wr  # halves

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True); p.add_argument("--dataset-root", required=True)
    p.add_argument("--sim-render", required=True); p.add_argument("--vis-csv", required=True)
    p.add_argument("--episodes", type=int, nargs="+", required=True); p.add_argument("--spec", nargs="+", required=True)
    p.add_argument("--coeff", type=float, default=-0.01); p.add_argument("--margin", type=int, default=15)
    p.add_argument("--dump", default=None, help="dir: save composite frame 30 of the first episode for every spec, then exit")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    bb = {int(r["ep"]): [float(x) for x in r["bbox"].strip("()").split(",")] for r in csv.DictReader(open(a.vis_csv)) if r["bbox"]}
    ck = Path(a.checkpoint); cfg = PreTrainedConfig.from_pretrained(str(ck)); cfg.temporal_ensemble_coeff = a.coeff; cfg.n_action_steps = 1
    policy = get_policy_class(json.load(open(ck / "config.json"))["type"]).from_pretrained(str(ck), config=cfg).eval().to("cuda")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ck))
    repo = Path(a.dataset_root).name; res = {}
    for spec in a.spec:
        meds = {}
        for ep in a.episodes:
            ds = LeRobotDataset(repo_id=repo, root=a.dataset_root, episodes=[ep]); sd = Path(a.sim_render) / f"bottle_ref_cl_ep{ep:02d}_v0"
            m = region(spec, bb[ep], a.margin); policy.reset(); out, rec = [], []
            for i in range(len(ds)):
                it = ds[i]
                sfl = jpg(sd / "front-left" / f"frame_{max(i - 3, 0):05d}.jpg"); swr = jpg(sd / "wrist" / f"frame_{max(i - 1, 0):05d}.jpg")
                fl, wr = compose(spec, it[FL], it[WR], sfl, swr, m)
                if a.dump:
                    if i == 30:
                        Path(a.dump).mkdir(parents=True, exist_ok=True)
                        Image.fromarray((fl.permute(1, 2, 0).numpy() * 255).astype("uint8")).save(f"{a.dump}/{spec}_ep{ep:02d}_fl.jpg"); break
                    continue
                b = {"observation.state": it["observation.state"].unsqueeze(0), FL: fl.unsqueeze(0), WR: wr.unsqueeze(0), "task": [it.get("task", "")]}
                with torch.no_grad(): out.append(post(policy.select_action(pre(b)))[0].float().cpu().numpy())
                rec.append(it["action"].numpy())
            if a.dump: break
            meds[str(ep)] = float(np.median(np.abs(np.stack(out) - np.stack(rec))[:, :5].mean(1)))
        if a.dump: continue
        res[spec] = {"per_ep": meds, "median": float(np.median(list(meds.values())))}
        print(f"{spec:10s} median {res[spec]['median']:.2f}  per-ep {[round(v,1) for v in meds.values()]}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
