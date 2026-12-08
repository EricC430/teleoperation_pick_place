"""Shared helpers for h23 (2026-12-08). load / z_of / events are verbatim copies from h18_bottle_aimfix_failures.py
(h18 cannot be imported on Linux: its import chain reads Windows-only datasets)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import measure_pan_circle as PC  # noqa: E402
from measure_link_tilt import ARM_RISER_HEIGHT_M, JOINTS  # noqa: E402

FPS = 15
OUT = Path("outputs/grip_chunks")
L = "data/huggingface/lerobot/"
E = L + "ericc430/"
R1206 = "rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411"
CKPT = "data/train/bottle_real164_sim96_1121_augfl_fldrop_p30_w30/checkpoints/200000/pretrained_model"


def meta(name):
    x = pd.read_csv(f"episode_meta/{name}.csv", encoding="utf-8-sig").dropna(subset=["episode_index"])
    x["episode_index"] = x.episode_index.astype(int)
    return x.set_index("episode_index")


def fk(v):
    return PC.fk_tip_above_table_cm(dict(zip(JOINTS, v)), ARM_RISER_HEIGHT_M)

def load(root):
    fs = sorted(Path(root, "data").rglob("*.parquet"))
    t = pd.concat([pq.read_table(f, columns=["episode_index", "frame_index", "action", "observation.state"]).to_pandas() for f in fs])
    t = t.sort_values(["episode_index", "frame_index"])
    return t.episode_index.values, np.stack(t.action.values), np.stack(t["observation.state"].values)


def z_of(x):
    return np.array([PC.fk_tip_above_table_cm(dict(zip(JOINTS, v)), ARM_RISER_HEIGHT_M) for v in x])


def events(a, s):
    g, gs = a[:, 5], s[:, 5]
    op = g >= 75
    out, n, t = [], len(g), 0
    while t < n:
        if not op[t]:
            t += 1; continue
        u = t
        while u + 1 < n and op[u + 1]:
            u += 1
        t0 = u
        nxt = next((k for k in range(t0 + 1, n) if op[k]), n)
        if nxt - t0 < 5:
            t = nxt; continue
        gmin = g[t0:nxt].min()
        above = np.flatnonzero(g[t0:nxt] > gmin + 6)
        imin = int(np.argmin(g[t0:nxt]))
        rel = [k for k in above if k > imin]
        t2 = t0 + rel[0] if rel else nxt - 1
        smin = gs[t0:t2 + 1].min()
        t1 = t0 + int(np.argmax(gs[t0:t2 + 1] <= smin + 1.0))
        out.append(dict(t0=t0, t1=t1, t2=t2, released=bool(rel)))
        t = nxt
    return out

