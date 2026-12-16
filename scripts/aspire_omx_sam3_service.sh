#!/usr/bin/env bash
# SAM3 as ASPIRE's service (127.0.0.1:8114), run in the huggingface/lerobot-gpu image like aspire_omx_graspnet_service.sh (2026-12-10):
#   - SAM3 source: ~/ASPIRE/third_party/sam3 (git submodule, fork Max-Fu/sam3 @ 6fe87d6); weights facebook/sam3 (gated, access granted) cached
#     in ~/.cache/huggingface (3.3 GB), shared with every other HF user on this account
#   - extra pure-Python deps in ~/isaaclab_volume/aspire_pydeps (ftfy, iopath, regex, timm, pycocotools, ...; installed --no-deps so numpy stays the image's)
#   - USER/LOGNAME are set because the host uid has no passwd entry in the image and torch's inductor cache calls getpass.getuser()
# usage: scripts/aspire_omx_sam3_service.sh [start|stop|logs]
set -euo pipefail
V=$HOME/isaaclab_volume
case "${1:-start}" in
  start)
    docker rm -f aspire-sam3 >/dev/null 2>&1 || true
    docker run -d --name aspire-sam3 --gpus all --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER=sam3 -e LOGNAME=sam3 \
      -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor -e HF_HOME=/hf -e PYTHONPATH=/aspire/src:/aspire/third_party/sam3:/deps \
      -v "$HOME/ASPIRE:/aspire:ro" -v "$V/aspire_pydeps:/deps:ro" -v "$HOME/.cache/huggingface:/hf" \
      huggingface/lerobot-gpu:latest bash -lc 'cd /tmp && python -m cap_harness.providers.sam3.service --device cuda --host 127.0.0.1 --port 8114' >/dev/null
    for i in $(seq 60); do curl -sf http://127.0.0.1:8114/healthz >/dev/null && { echo "up on :8114"; exit 0; }; sleep 3; done
    docker logs aspire-sam3 | tail -20; exit 1 ;;
  stop) docker rm -f aspire-sam3 ;;
  logs) docker logs aspire-sam3 | tail -40 ;;
esac
