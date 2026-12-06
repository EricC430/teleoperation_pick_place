#!/bin/bash
# 1b condition B (docs/sim_real_gap_plan.md): physics replay that tracks the REAL recorded state of the 300k bottle run, then a
# dr_render of it in the closed loop's room+wood scene -> sim images paired with the real state. One episode at a time.
# usage: s10_replay_state_batch.sh <first_ep> <last_ep>      (prep: scripts/prep_closed_loop_replay.py -> meas_bottle300/cl_epNN)
# NOTE: cwd must be /tmp (physics_replay.P() returns a relative path as is when it exists under the cwd -> empty robot).
E0=$1; E1=$2
V=/workspace/test_isaaclab; R=$V/omx_repo; M=$V/s10_action_track/meas_bottle300; H=$HOME/isaaclab_volume/s10_action_track/meas_bottle300
OBJ=$V/dr/bdemo_v3_20261121_normal_A1/objects/bottle_ref.usd
mkdir -p $HOME/isaaclab_volume/omx_sim && cp "$(dirname "$0")"/../sim/*.py $HOME/isaaclab_volume/omx_sim/
for i in $(seq $E0 $E1); do
  EP=$(printf "cl_ep%02d" $i)
  [ -f $H/render_state/bottle_ref_${EP}_v0/manifest.json ] && { echo "skip $EP"; continue; }
  echo "$(date +%T) start $EP"
  rm -rf $H/$EP/replay_state
  docker exec isaac-lab bash -c "cd /tmp && OMX_REPO=$R PYTHONUNBUFFERED=1 /isaac-sim/python.sh $V/omx_sim/physics_replay.py ep=$M/$EP cand=fit cands=$M/fit_candidate.json intr=$R/calibration/2026-10-07_camera_intrinsics_front-left.json ext=$R/calibration/2026-10-14_camera_extrinsics_front-left.json selfcol=1 finger_coll=sdf finger_links=link0,link1,link2,link3,link4,link5,link6,link7 phys_hz=480 start_ramp_steps=300 cup_asset=$OBJ out=$M/$EP/replay_state render=0 pose_log=1 config_report=none > $M/replay_$EP.log 2>&1"
  [ -f $H/$EP/replay_state/physics_log.json ] || { echo "$(date +%T) FAIL replay $EP"; continue; }
  docker exec isaac-lab bash -c "cd /tmp && OMX_REPO=$R PYTHONUNBUFFERED=1 /isaac-sim/python.sh $V/omx_sim/dr_render.py config=$R/sim/dr_config.json ep=$M/$EP log=$M/$EP/replay_state/physics_log.json object=$OBJ object_id=bottle_ref variants=0 out=$M/render_state override_file=$R/sim/dr_scene_s10_real_like_room_wood_bottle.json > $M/render_$EP.log 2>&1"
  echo "$(date +%T) done $EP: $([ -f $H/render_state/bottle_ref_${EP}_v0/manifest.json ] && echo ok || echo FAIL render)"
done
