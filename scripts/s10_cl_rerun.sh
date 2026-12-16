#!/bin/bash
# S10 bottle closed loop in sim, one episode at a time (parallel runs are 10-20x slower per frame, worklog 2026-12-01).
# Rebuilt 2026-12-05 from physics_log.json["args"] of the 2026-12-02 room+wood batch (the original room_seq.sh was not kept).
# usage: MODEL=r164s96|aim28k300 s10_cl_rerun.sh <tag> <first_ep> <last_ep>   e.g. rerun1 0 35  (result dir cl_<MODEL>room_<tag>_tem001)
# NOTE: run from cwd /tmp: physics_replay.P() returns a relative path as is when it exists under the cwd, and USD then cannot resolve the robot asset (empty robot, StopIteration at LINK5).
# needs: policy server container "s10-rerun-policy" on :5555 (see scripts/s10_cl_rerun_policy.sh), container isaac-lab up.
TAG=$1; E0=$2; E1=$3; MODEL=${MODEL:-r164s96}
# 2026-12-09: SCENE = scene override file under sim/, SCN = its tag in the result dir name (defaults = the room+wood scene, unchanged)
SCENE=${SCENE:-dr_scene_s10_real_like_room_wood_bottle.json}; SCN=${SCN:-room}
V=/workspace/test_isaaclab; R=$V/omx_repo; S=$V/s10_action_track; M=$S/meas_bottle
# refresh the copies the way sim/run_in_container.sh does
mkdir -p $HOME/isaaclab_volume/omx_sim && cp "$(dirname "$0")"/../sim/*.py $HOME/isaaclab_volume/omx_sim/ && cp "$(dirname "$0")"/../sim/$SCENE $HOME/isaaclab_volume/omx_repo/sim/
for i in $(seq $E0 $E1); do
  EP=$(printf "cl_ep%02d" $i); OUT=$M/$EP/cl_${MODEL}${SCN}_${TAG}_tem001
  HOSTOUT=$HOME/isaaclab_volume/s10_action_track/meas_bottle/$EP/cl_${MODEL}${SCN}_${TAG}_tem001
  [ -f $HOSTOUT/physics_log.json ] && { echo "skip $EP (done)"; continue; }
  rm -rf $HOSTOUT $HOME/isaaclab_volume/s10_action_track/render_cl_${MODEL}${SCN}_${TAG}_tem001/bottle_ref_${EP}_v0
  echo "$(date +%T) start $EP"
  docker exec -d isaac-lab bash -c "cd /tmp && OMX_REPO=$R /isaac-sim/python.sh $V/omx_sim/dr_render.py config=$R/sim/dr_config.json ep=$M/$EP log=$OUT/init_log.json object=$V/dr/bdemo_v3_20261121_normal_A1/objects/bottle_ref.usd object_id=bottle_ref variants=0 out=$S/render_cl_${MODEL}${SCN}_${TAG}_tem001 override_file=$R/sim/$SCENE serve=5600 > $S/render_${EP}_${MODEL}${SCN}_${TAG}.log 2>&1"
  docker exec isaac-lab bash -c "cd /tmp && OMX_REPO=$R PYTHONUNBUFFERED=1 /isaac-sim/python.sh $V/omx_sim/physics_replay.py ep=$M/$EP cand=fit cands=$M/fit_candidate.json intr=$R/calibration/2026-10-07_camera_intrinsics_front-left.json ext=$R/calibration/2026-10-14_camera_extrinsics_front-left.json wrist_intr=$R/calibration/2026-10-07_camera_intrinsics_wrist.json wrist_ext=$R/calibration/2026-10-30_camera_extrinsics_wrist_cad_lens.json wrist_near_m=0.0002 selfcol=1 finger_coll=sdf finger_links=link0,link1,link2,link3,link4,link5,link6,link7 phys_hz=480 cup_asset=$V/dr/bdemo_v3_20261121_normal_A1/objects/bottle_ref.usd pose_log=1 config_report=none vel_ff=1 grip_lag=1.25 act_lag=1.66,2.07,1.19,2.39,2.16 act_bias_deg=-0.11,2.02,0.64,2.72,0.03 start_ramp_steps=300 policy=127.0.0.1:5555 render_port=5600 out=$OUT" > $HOSTOUT.stdout.log 2>&1
  # the render server never exits by itself: stop it by PID (not pkill -f)
  for p in $(docker exec isaac-lab ps -eo pid,args | grep "dr_render.py" | grep "serve=5600" | grep -v grep | awk '{print $1}'); do docker exec isaac-lab kill $p; done
  sleep 5
  echo "$(date +%T) done $EP: $([ -f $HOSTOUT/physics_log.json ] && echo ok || echo NO physics_log)"
done
