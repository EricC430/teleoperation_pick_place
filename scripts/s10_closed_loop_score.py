#!/usr/bin/env python3
"""S10 closed loop: outcome per episode from the sim object's logged pose, next to the real run's outcome.

Classes (object pose only, no video):
  bin        ends inside the bin (|xy - bin centre| < bin top radius, z above the bin floor)
  dropped    carried: max z >= CARRY_Z (12 cm), ends outside the bin
  knocked    max z between 5 cm and CARRY_Z, ends outside the bin (hit / flicked up, not carried: in the 36+36 bottle
             runs of 2026-12-01 the max z of such episodes was 6.1-8.9 cm, carried-to-bin ones 46.8-55.9 cm, nothing
             in between except four carried-but-missed at 16.6-52.6 cm; ep07 checked on video: bottle knocked over)
  toppled    never lifted 5 cm, ends lying (z of the object origin > 2 cm: a standing object sits at ~0)
  pushed     never lifted, still standing, moved > 2 cm
  untouched  moved <= 2 cm
"success" = bin. The real column is the real closed loop the start pose and placement came from -- usually a
DIFFERENT model, so it gives the difficulty of the point, not a paired comparison.

Plain python (no numpy), host or container:
    python3 scripts/s10_closed_loop_score.py <meas dir> <tag> [<tag> ...] [--csv out.csv]
    e.g. python3 scripts/s10_closed_loop_score.py ~/isaaclab_volume/s10_action_track/meas_bottle sim96_tem001 r164s96_tem001
"""
import argparse
import csv
import json
import math
from pathlib import Path

CARRY_Z = 0.12   # m, gap in the 2026-12-01 bottle data (see docstring)


def classify(log, start_xy, binfo):
    z = [r["cup_xyz"][2] for r in log]
    x, y, ze = log[-1]["cup_xyz"]
    lifted = max(z) >= 0.05
    if binfo:
        cx, cy, _ = binfo["center_xyz"]
        floor_z = binfo["center_xyz"][2] + binfo.get("floor", 0.01)
        if math.hypot(x - cx, y - cy) < binfo["top_dia"] / 2 and ze > floor_z - 0.005:
            return "bin", max(z)
    moved = math.hypot(x - start_xy[0], y - start_xy[1])
    if lifted:
        return ("dropped" if max(z) >= CARRY_Z else "knocked"), max(z)
    if ze > 0.02:
        return "toppled", max(z)
    return ("pushed" if moved > 0.02 else "untouched"), max(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meas")
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--csv")
    a = ap.parse_args()
    M = Path(a.meas).expanduser()
    rows = []
    for ed in sorted(M.glob("cl_ep*")):
        E = json.load(open(ed / "episode.json"))
        row = {"ep": ed.name[5:], "placement": E["placement"], "real": E["outcome"]}
        for t in a.tags:
            f = ed / f"cl_{t}" / "physics_log.json"
            if not f.exists():
                row[t] = "-"
                continue
            L = json.load(open(f))
            c, zmax = classify(L["log"], E["cup_xy_m"], L.get("bin"))
            row[t] = c
            row[t + "_zmax_cm"] = round(100 * zmax, 1)
        rows.append(row)
    w = max(len(t) for t in a.tags) + 2
    print(f"{'ep':4s}{'pt':5s}{'real':11s}" + "".join(f"{t:{w}s}" for t in a.tags))
    for r in rows:
        print(f"{r['ep']:4s}{r['placement']:5s}{r['real']:11s}" + "".join(f"{r[t]:{w}s}" for t in a.tags))
    print("-" * (20 + w * len(a.tags)))
    n_real = sum(r["real"] == "success" for r in rows)
    print(f"real success {n_real}/{len(rows)}")
    for t in a.tags:
        done = [r for r in rows if r[t] != "-"]
        ok = sum(r[t] == "bin" for r in done)
        cnt = {}
        for r in done:
            cnt[r[t]] = cnt.get(r[t], 0) + 1
        both = sum(r[t] == "bin" and r["real"] == "success" for r in done)
        print(f"{t}: bin {ok}/{len(done)}  {cnt}  (bin & real success: {both})")
    if a.csv:
        keys = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
