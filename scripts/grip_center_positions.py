#!/usr/bin/env python3
"""Bottle position for a physics replay from where the replayed gripper actually closes (2026-12-04).

The real bottle was placed by eye on the placement sticker, so the nominal placement point is 1-2 cm off in every
episode. This puts the bottle where the sim gripper closes in an earlier validation of the same episode instead:

    xy = end_effector_link xy at the start of the LAST close  -  back_cm along the base->bottle direction
         + noise (radial sigma_r, lateral sigma_l, each clipped at clip_sigma), drawn ONCE per episode (seeded by
           dataset name + episode index; --try N > 0 draws again with seed "<dataset>:<episode>:tryN")

end_effector_link is the point between the fingertips (URDF). back_cm 3.0 / sigma 0.8, 1.3 = mean / sd of
(fingertip centre - nominal bottle) over the 72 accepted bottle replays (bdemo_v3_20261121 normal / precise /
recovery_A1_tight + baimfix_v3_20261204), docs/worklog/2026-12-04_bottle_grip_center.md. The arm path does not
depend on the bottle before contact, so the earlier replay's close frame is the same in the new one.

2026-12-05 (Boyu00: the bottle does not have to be at the centre, only where the replay picks it up): an episode whose
draw is not accepted may be drawn again (--try 1, 2, ... with --episodes); the accepted placement of each episode is then
taken from whichever run accepted it (scripts/dr_union_validated.py). The number of tries is kept in episode.json.

Plain python (no numpy), host or container:
    python3 scripts/grip_center_positions.py <validated work dir> <source dir> <out source dir> [--back-cm 3.0]
        [--sigma-r 0.8] [--sigma-l 1.3] [--clip-sigma 2] [--no-noise] [--episodes 3,5] [--try 1]
Writes <out>/cl_epNN/ (copies of the source episode files, episode.json with the new cup_xy_m, the old one in
cup_xy_m_nominal, and cup_xy_source / grip_center details) and <out>/grip_center.json (one row per episode).
"""
import argparse
import json
import math
import random
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("work"); ap.add_argument("source"); ap.add_argument("out")
ap.add_argument("--back-cm", type=float, default=3.0)
ap.add_argument("--sigma-r", type=float, default=0.8)
ap.add_argument("--sigma-l", type=float, default=1.3)
ap.add_argument("--clip-sigma", type=float, default=2.0)
ap.add_argument("--no-noise", action="store_true")
ap.add_argument("--object", default="bottle_ref")
ap.add_argument("--episodes", default="", help="comma list of episode indices (default: all in the work dir)")
ap.add_argument("--try", dest="try_", type=int, default=0, help="0 = the first draw; N > 0 = the N-th re-draw")
a = ap.parse_args()
W, SRC, OUT = Path(a.work).expanduser(), Path(a.source).expanduser(), Path(a.out).expanduser()
OUT.mkdir(parents=True, exist_ok=True)
for f in SRC.glob("*.json"):   # fit_candidate.json etc.
    shutil.copy2(f, OUT / f.name)

rows = []
for s in json.load(open(W / "validate_summary.json")):
    if s.get("object", a.object) != a.object:
        continue
    e = s["episode"]
    if a.episodes and e not in {int(x) for x in a.episodes.split(",")}:
        continue
    log = W / "validate" / a.object / f"cl_ep{e:02d}" / "physics_log.json"
    L = json.load(open(log)); names = [n.split("/")[-1] for n in L["link_bodies"]]
    c = s["closes"][-1]["start"]
    r = next(r for r in L["log"] if r["frame"] >= c)
    ee = r["link_poses"][names.index("end_effector_link")]; base = r["link_poses"][names.index("link0")]
    ux, uy = ee[0] - base[0], ee[1] - base[1]; n = math.hypot(ux, uy); ux, uy = ux / n, uy / n   # radial (base -> grip)
    E = json.load(open(SRC / f"cl_ep{e:02d}" / "episode.json"))
    rng = random.Random(f"{E['dataset']}:{e}" + (f":try{a.try_}" if a.try_ else ""))
    k = a.clip_sigma
    dr = 0.0 if a.no_noise else max(-k, min(k, rng.gauss(0, 1))) * a.sigma_r
    dl = 0.0 if a.no_noise else max(-k, min(k, rng.gauss(0, 1))) * a.sigma_l
    back = a.back_cm - dr   # + dr = bottle farther from the base
    x = ee[0] - back / 100 * ux - dl / 100 * uy
    y = ee[1] - back / 100 * uy + dl / 100 * ux
    od = OUT / f"cl_ep{e:02d}"; od.mkdir(exist_ok=True)
    for f in (SRC / f"cl_ep{e:02d}").iterdir():
        if f.is_file() and f.name != "episode.json":
            shutil.copy2(f, od / f.name)
    nom = E.get("cup_xy_m_nominal", E["cup_xy_m"])
    E["cup_xy_m_nominal"] = nom; E["cup_xy_m"] = [round(x, 5), round(y, 5)]
    E["cup_xy_source"] = "grip_center"
    E["grip_center"] = {"from_log": str(log), "close_frame": c, "ee_xyz": ee[:3], "back_cm": a.back_cm,
                        "noise_radial_cm": round(dr, 3), "noise_lateral_cm": round(dl, 3), "clip_sigma": k, "try": a.try_,
                        "sigma_r_cm": a.sigma_r, "sigma_l_cm": a.sigma_l}
    json.dump(E, open(od / "episode.json", "w"))
    d = math.hypot(x - nom[0], y - nom[1]) * 100
    rows.append({"episode": e, "placement": E["placement"], "nominal": nom, "new": E["cup_xy_m"], "shift_cm": round(d, 2),
                 "noise_radial_cm": round(dr, 2), "noise_lateral_cm": round(dl, 2), "try": a.try_, "was_accepted": bool(
                     s["real_success"] and s["task_success"] and sum((s.get("penetration") or {"frames_through": [0]})["frames_through"]) == 0)})
    print(f"ep{e:02d} {E['placement']:4s} shift {d:4.1f} cm  noise r {dr:+.2f} l {dl:+.2f}  was {'acc' if rows[-1]['was_accepted'] else 'rej'}")
json.dump(rows, open(OUT / "grip_center.json", "w"), indent=1)
print(len(rows), "episodes ->", OUT)
