#!/bin/bash
# policy server for scripts/s10_cl_rerun.sh, TE -0.01 (n_action_steps forced to 1), port 5555
# usage: [CKPT=<run>/checkpoints/<step>] s10_cl_rerun_policy.sh   (default r164s96 200k)
CKPT=${CKPT:-bottle_real164_sim96_1121_augfl_fldrop_p30_w30/checkpoints/200000}
cd "$(dirname "$0")/.."
docker rm -f s10-rerun-policy >/dev/null 2>&1
docker run -d --name s10-rerun-policy --network host --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e USER=u -e LOGNAME=u -e TORCH_HOME=/tmp/torch -e XDG_CACHE_HOME=/tmp/c -e HF_HOME=/tmp/hf -e TORCHINDUCTOR_CACHE_DIR=/tmp/ti -v $PWD:/w -w /w huggingface/lerobot-gpu python scripts/s10_policy_server.py --checkpoint data/train/$CKPT/pretrained_model --temporal-ensemble-coeff -0.01 --port 5555
