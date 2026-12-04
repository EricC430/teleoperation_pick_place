#!/usr/bin/env python3
"""One work dir for the render step from several validated runs of the same episodes (2026-12-05).

The same real episodes were validated with different bottle placements: the nominal placement point
(bdemo_v3_20261121_*, baimfix_v3_20261204), the grip centre + noise (bgrip_20261204_*, scripts/grip_center_positions.py)
and re-draws of the noise for the episodes no placement had picked up (bgrip_tryN_*). Boyu00 2026-12-05: the bottle only
has to be somewhere the replay picks it up. Each episode gets the replay of the FIRST run (in the order given) that
accepted it (scripts/dr_collect.py accepted); episodes no run accepted are listed and left out.

    python3 scripts/dr_union_validated.py --out <new work dir> <work dir> [<work dir> ...]

Writes <out>/validate_summary.json (the chosen entries, unchanged: ep_dir and log still point into the run they came from,
plus "union_from" = that run), <out>/union.json (per episode: which run, which runs were tried) and copies dr_config.json,
objects/, links*.npz from the first run. Then: scripts/dr_collect.py --work <out> --source <any of the source dirs>
--steps render,export (render reads only validate_summary.json, the objects and dr_config.json from the work dir).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dr_collect import accepted  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("runs", nargs="+")
a = ap.parse_args()
out = Path(a.out).expanduser().resolve()
runs = [Path(r).expanduser().resolve() for r in a.runs]
if (out / "validate_summary.json").exists():
    sys.exit(f"{out} already has a validate_summary.json")
out.mkdir(parents=True)

datasets = set()
chosen, tried = {}, {}
for r in runs:
    for s in json.load(open(r / "validate_summary.json")):
        E = json.load(open(Path(s["ep_dir"]) / "episode.json"))
        datasets.add(E["dataset"])
        key = (s["object"], E["dataset"], s["episode"])
        tried.setdefault(key, []).append({"run": str(r), "accepted": accepted(s), "cup_xy_m": E["cup_xy_m"],
                                          "cup_xy_source": E.get("cup_xy_source", "nominal"),
                                          "try": E.get("grip_center", {}).get("try")})
        if key not in chosen and accepted(s):
            chosen[key] = dict(s, union_from=str(r))
if len(datasets) != 1:
    sys.exit(f"runs mix datasets {sorted(datasets)}; one union per dataset")

for f in ("dr_config.json", "links.npz", "links_samples_200um.npz"):
    if (runs[0] / f).exists():
        shutil.copy2(runs[0] / f, out / f)
shutil.copytree(runs[0] / "objects", out / "objects")
(out / "logs").mkdir()

summary = [chosen[k] for k in sorted(chosen)]
json.dump(summary, open(out / "validate_summary.json", "w"), indent=1)
rows = [{"object": k[0], "dataset": k[1], "episode": k[2], "chosen": chosen[k]["union_from"] if k in chosen else None,
         "tried": tried[k]} for k in sorted(tried)]
json.dump({"runs": [str(r) for r in runs], "episodes": rows}, open(out / "union.json", "w"), indent=1)
for r in runs:
    print(f"  {sum(1 for x in rows if x['chosen'] == str(r)):3d} from {r.name}")
miss = [x["episode"] for x in rows if x["chosen"] is None]
print(f"{len(summary)}/{len(rows)} episodes accepted in some run -> {out}" + (f"; none: {miss}" if miss else ""))
