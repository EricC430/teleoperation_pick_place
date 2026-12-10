"""Does SAM3 find the bottle in the sim front-left image? (service on :8114: scripts/aspire_omx_sam3_service.sh start)
Per placement: reset -> segment_text(prompt) through ASPIRE's CapApi -> compare with the oracle mask (privileged object pose + depth) and save an overlay.
    uv run --no-project --with numpy --with scipy --with requests --with opencv-python-headless --with pillow python -I scripts/aspire_omx_sam3_check.py
"""
import argparse, os, sys
from pathlib import Path
import cv2, numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ.get("ASPIRE_SRC", str(Path.home() / "ASPIRE" / "src")))
from aspire_omx.api_factory import build_api
from aspire_omx.backend import SimConfig, sample_object_xy
from aspire_omx.env_adapter import OmxAdapter
from aspire_omx.ik import DEFAULT_LIMITS
from cap_harness.contracts import Segmentation
from cap_harness.geometry import mask_to_point_cloud
from cap_harness.providers.sam3.client import Sam3Provider

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0,1,2,5"); ap.add_argument("--prompts", default="plastic bottle,bottle,water bottle")
ap.add_argument("--camera", default="front-left"); ap.add_argument("--out", default=str(REPO / "outputs/sam3_check_1210")); a = ap.parse_args()
prov = Sam3Provider("http://127.0.0.1:8114", timeout_s=300.0); assert prov.health(), "SAM3 service not up on :8114"
for seed in [int(s) for s in a.seeds.split(",")]:
    ad = OmxAdapter(SimConfig(max_steps=6), joint_limits_rad=DEFAULT_LIMITS)
    try:
        obs = ad.reset({"object_xy_m": list(sample_object_xy(seed))}, seed=seed); api = build_api(ad, segmentation_provider=prov)
        cam = obs.cameras[a.camera]; ob = ad._builder.object_pose_base(ad.debug_object_pose_world(), ad._raw.link_poses_now)[:3, 3]   # PRIVILEGED, scoring only
        full = Segmentation(mask=cam.depth_m > 0, label="scene", score=1.0, camera_name=a.camera, frame=cam.frame)
        P = mask_to_point_cloud(cam, full, target_frame="robot_base").points
        valid = (cam.depth_m > 0); idx = np.argwhere(valid)
        near = (np.hypot(P[:, 0] - ob[0], P[:, 1] - ob[1]) < 0.045) & (P[:, 2] > ob[2] + 0.005)
        oracle = np.zeros(cam.depth_m.shape, bool); oracle[idx[near, 0], idx[near, 1]] = True
        print(f"\nseed {seed}: bottle at base {np.round(ob[:2], 3)}; oracle mask {oracle.sum()} px")
        for prompt in a.prompts.split(","):
            r = api.segment_text(a.camera, prompt)
            if not r.ok: print(f"  '{prompt}': FAILED {r.error.message}"); continue
            best = max(r.segmentations, key=lambda s: (s.mask & oracle).sum() / max((s.mask | oracle).sum(), 1))
            iou = (best.mask & oracle).sum() / max((best.mask | oracle).sum(), 1)
            top = max(r.segmentations, key=lambda s: s.score)
            iou_top = (top.mask & oracle).sum() / max((top.mask | oracle).sum(), 1)
            print(f"  '{prompt}': {len(r.segmentations)} masks; top-score mask score {top.score:.2f} area {top.mask.sum()} IoU {iou_top:.2f}; best-IoU mask IoU {iou:.2f}")
            if prompt == a.prompts.split(",")[0]:
                img = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2BGR).copy()
                img[oracle] = (0.5 * img[oracle] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
                img[top.mask] = (0.5 * img[top.mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
                cv2.imwrite(f"{a.out}/seed{seed}_{prompt.replace(' ', '_')}.jpg", img)
    finally:
        ad.close()
print(f"\noverlays (green = oracle, red = SAM3 top-score mask) in {a.out}")
