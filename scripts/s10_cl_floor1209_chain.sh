#!/bin/bash
# 2026-12-09: S10 sim closed loop in the 12/09 floor scene (sim/dr_scene_s10_floor_1209_bottle.json: dorm layout, 12/09 look),
# 36 eps each, TE -0.01, for the two models run on the real arm on 12/09: r164s96 200k, then r164sv4 400k.
# Question (Boyu, 12/09): does sim reproduce what the real arm showed on 12/09 (v4 aims far off; r164s96 aims but knocks the bottle over)?
# usage: nohup scripts/s10_cl_floor1209_chain.sh > <log> 2>&1 &
HERE="$(cd "$(dirname "$0")/.." && pwd)"
log() { echo "$(date '+%m-%d %T') $*"; }
for spec in "r164s96k200 bottle_real164_sim96_1121_augfl_fldrop_p30_w30/checkpoints/200000" \
            "v4k400 bottle_real164_simv4_1207_augfl_fldrop_p30_w30/checkpoints/400000"; do
  set -- $spec; tag=$1; ckpt=$2
  log "=== $tag: start policy server ($ckpt)"
  CKPT=$ckpt bash "$HERE/scripts/s10_cl_rerun_policy.sh"
  for i in $(seq 1 60); do docker logs s10-rerun-policy 2>&1 | grep -q READY && break; sleep 5; done
  docker logs s10-rerun-policy 2>&1 | grep -E '^policy|READY' || { log "policy server not ready, abort"; docker logs --tail 20 s10-rerun-policy; exit 1; }
  (cd /tmp && MODEL=$tag SCENE=dr_scene_s10_floor_1209_bottle.json SCN=floor1209 bash "$HERE/scripts/s10_cl_rerun.sh" 1 0 35)
  docker rm -f s10-rerun-policy >/dev/null
  log "=== $tag: episodes done, scoring"
  python3 "$HERE/scripts/s10_closed_loop_score.py" "$HOME/isaaclab_volume/s10_action_track/meas_bottle" ${tag}floor1209_1_tem001 \
    --csv "$HERE/outputs/s10_closed_loop/bottle_cl36_floor1209_${tag}_tem001.csv"
done
log "ALL DONE"
