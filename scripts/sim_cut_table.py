#!/usr/bin/env python3
"""Cut table for an exported sim dataset from the real dataset's hand-checked cut table (2026-12-05).

The aimfix demos are trained cut (episode_meta/omx_pick_place_pilot_plastic_bottle_aimfix_A1_cut.csv: drop the
deliberate offset approach; ep4 / ep16 split in two, docs/worklog/2026-11-16_aimfix_split.md). A rendered sim episode
is the same frames as its source episode (dr_render.py renders every source frame, stride 1; action and state are the
source's), so each sim episode takes its source episode's rows: same cut_frame / end_frame, and the extra row of a split
episode becomes a new sim episode, as in the real _cut dataset. The sim dataset's meta/sim_provenance.json says which
source episode each sim episode is.

    python3 scripts/sim_cut_table.py <sim dataset root> <source cut csv> <out csv>
    ./scripts/run_container.sh python scripts/trim_recovery_prefix.py --src <sim dataset root> --dst <root>_cut --cuts <out csv>

Episodes of another source dataset (a mixed export) are kept whole (cut 0, no end). Checks that every rendered episode
has the source length (the cut frames would be off otherwise).
"""
import csv
import json
import sys
from pathlib import Path

root, cut_csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = list(csv.DictReader(open(cut_csv, encoding="utf-8-sig")))
src_name = cut_csv.stem[:-4] if cut_csv.stem.endswith("_cut") else cut_csv.stem
by_src = {}
for r in rows:
    by_src.setdefault(int(r["episode_index"]), []).append(r)
prov = json.load(open(root / "meta/sim_provenance.json"))["episodes"]
info = json.load(open(root / "meta/info.json"))
out_rows, n_cut, n_whole = [], 0, 0
for p in prov:
    ep, sep = p["episode_index"], int(p["source_episode_id"])
    if p.get("source_dataset") != src_name:
        out_rows.append({"episode_index": ep, "cut_frame": 0, "end_frame": "", "source_dataset": p.get("source_dataset"),
                         "source_episode": sep, "note": "other dataset, whole"})
        n_whole += 1
        continue
    if sep not in by_src:
        sys.exit(f"sim ep {ep}: source ep {sep} not in {cut_csv}")
    man = json.load(open(Path(p["render_dir"]) / "manifest.json"))
    fi = [f["frame_index"] for f in man["frames"]]
    if fi != list(range(len(fi))):
        sys.exit(f"sim ep {ep}: rendered frames are not 0..{len(fi) - 1} (stride / max_frames?)")
    for r in by_src[sep]:
        end = r.get("end_frame") or ""
        if int(r["cut_frame"]) >= len(fi) or (end and int(end) >= len(fi)):
            sys.exit(f"sim ep {ep}: cut {r['cut_frame']}..{end} outside its {len(fi)} frames")
        out_rows.append({"episode_index": ep, "cut_frame": int(r["cut_frame"]), "end_frame": end, "source_dataset": src_name,
                         "source_episode": sep, "note": f"from {cut_csv.name} src ep {sep}"})
        n_cut += 1
# same order as the real table: one row per episode first, then the extra (split) rows - trim_recovery_prefix.py numbers
# the extra rows in CSV order after the last episode
first, extra, seen = [], [], set()
for r in out_rows:
    (extra if r["episode_index"] in seen else first).append(r); seen.add(r["episode_index"])
first.sort(key=lambda r: r["episode_index"])
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader(); w.writerows(first + extra)
print(f"{len(prov)} sim episodes ({info['total_episodes']} in info.json): {n_cut} cut rows from {src_name}, "
      f"{n_whole} other-dataset episodes whole, {len(extra)} split rows -> {len(prov) + len(extra)} episodes after the cut; {out}")
