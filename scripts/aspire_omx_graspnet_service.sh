#!/usr/bin/env bash
# Contact-GraspNet as ASPIRE's service (127.0.0.1:8115), SHARED with the existing install instead of a second copy (2026-12-10):
#   - code + weights: ~/isaaclab_volume/contact_graspnet_pytorch (the Feb 2026 checkout; upstream 2d71da4 + local edits; NOT the fork ASPIRE pins)
#   - Python/CUDA: the huggingface/lerobot-gpu image (torch 2.11+cu128 works on the 4090), nothing installed into it
#   - extra pure-Python deps: ~/isaaclab_volume/aspire_pydeps (trimesh + a pyrender STUB: training-only import)
#   - ASPIRE source mounted read-only; CAP_HARNESS_VENDOR_ROOT points the service at the shared checkout
# usage: scripts/aspire_omx_graspnet_service.sh [start|stop|logs]
set -euo pipefail
V=$HOME/isaaclab_volume
case "${1:-start}" in
  start)
    docker rm -f aspire-graspnet >/dev/null 2>&1 || true
    docker run -d --name aspire-graspnet --gpus all --network host --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -e PYTHONPATH=/aspire/src:/deps -e CAP_HARNESS_VENDOR_ROOT=/vendor \
      -v "$HOME/ASPIRE:/aspire:ro" -v "$V/contact_graspnet_pytorch:/vendor/contact_graspnet_pytorch:ro" -v "$V/aspire_pydeps:/deps:ro" \
      huggingface/lerobot-gpu:latest bash -lc 'cd /tmp && python -m cap_harness.providers.graspnet.service --device cuda --host 127.0.0.1 --port 8115' >/dev/null
    for i in $(seq 40); do curl -sf http://127.0.0.1:8115/healthz >/dev/null && { echo "up on :8115"; exit 0; }; sleep 2; done
    docker logs aspire-graspnet | tail -20; exit 1 ;;
  stop) docker rm -f aspire-graspnet ;;
  logs) docker logs aspire-graspnet | tail -40 ;;
esac
