#!/bin/bash
# 2026-12-08: S10 sim closed loop (bottle, room+wood scene, TE -0.01, 36 eps) for the v4 model
# bottle_real164_simv4_1207_augfl_fldrop_p30_w30 at 300k then 400k. sim_real_gap_plan.md v2 step 4.
# Waits for the training process (host PID $TRAIN_PID) to exit and for the 400k checkpoint, then runs
# the two checkpoints one after the other (parallel sim runs are 10-20x slower per frame).
# STEPS="200000" overrides the default "300000 400000" (2026-12-09).
# usage: [STEPS="..."] TRAIN_PID=<pid> nohup scripts/s10_cl_v4_chain.sh > <log> 2>&1 &
RUN=bottle_real164_simv4_1207_augfl_fldrop_p30_w30
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TRAIN_PID=${TRAIN_PID:-}
STEPS=${STEPS:-300000 400000}
log() { echo "$(date '+%m-%d %T') $*"; }

if [ -n "$TRAIN_PID" ]; then
  log "waiting for training PID $TRAIN_PID"
  while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 120; done
  log "training process gone"
fi
for step in $STEPS; do
  [ -f "$HERE/data/train/$RUN/checkpoints/$step/pretrained_model/model.safetensors" ] || { log "MISSING checkpoint $step, abort"; exit 1; }
done
sleep 30  # let the training container release the GPU

for step in $STEPS; do
  tag=v4k$((step / 1000))
  log "=== $tag: start policy server"
  CKPT=$RUN/checkpoints/$step bash "$HERE/scripts/s10_cl_rerun_policy.sh"
  for i in $(seq 1 60); do docker logs s10-rerun-policy 2>&1 | grep -q READY && break; sleep 5; done
  docker logs s10-rerun-policy 2>&1 | grep -E '^policy|READY' || { log "policy server not ready, abort"; docker logs --tail 20 s10-rerun-policy; exit 1; }
  (cd /tmp && MODEL=$tag bash "$HERE/scripts/s10_cl_rerun.sh" 1 0 35)
  docker rm -f s10-rerun-policy >/dev/null
  log "=== $tag: episodes done, scoring"
  python3 "$HERE/scripts/s10_closed_loop_score.py" "$HOME/isaaclab_volume/s10_action_track/meas_bottle" ${tag}room_1_tem001 \
    --csv "$HERE/outputs/s10_closed_loop/bottle_cl36_room_${tag}_tem001.csv"
done
log "ALL DONE"
