# Re-run the 400k mixed model on the 12-16 carton TE -0.01 rollout frames; store every raw chunk.
# Same method as h23/run_chunks.py. Run from the repo root inside the lerobot image (GPU).
import numpy as np, torch
from pathlib import Path
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
FL, WR = "observation.images.front-left", "observation.images.wrist"
ck = 'data/train/bottle_real164_sim96_carton_1212_augfl_fldrop_p30_w30/checkpoints/400000/pretrained_model'
name = 'rollout_omx_r164s96ct_400k_nas1_te-001_foil_carton_20261216_225531'
root = 'data/huggingface/lerobot/ericc430/' + name
cfg = PreTrainedConfig.from_pretrained(ck); cfg.temporal_ensemble_coeff = -0.01; cfg.n_action_steps = 1; cfg.device = 'cuda'; cfg.pretrained_backbone_weights = None   # weights come from the checkpoint
policy = get_policy_class('act').from_pretrained(ck, config=cfg).eval().to('cuda')
pre, post = make_pre_post_processors(policy.config, pretrained_path=ck, preprocessor_overrides={"device_processor": {"device": "cuda"}})
store = []; orig = policy.predict_action_chunk
def hook(batch, **kw):
    c = orig(batch, **kw); store.append(c.detach().clone()); return c
policy.predict_action_chunk = hook
for ep in range(5):
    ds = LeRobotDataset(repo_id=name, root=root, episodes=[ep]); policy.reset(); store.clear(); te = []; rec = []; st = []
    for i in range(len(ds)):
        it = ds[i]
        b = {"observation.state": it["observation.state"].unsqueeze(0), FL: it[FL].unsqueeze(0), WR: it[WR].unsqueeze(0), "task": [it.get("task", "")]}
        with torch.no_grad(): a = post(policy.select_action(pre(b)))
        te.append(a[0].float().cpu().numpy()); rec.append(it["action"].numpy()); st.append(it["observation.state"].numpy())
    ch = np.stack([post(c[0]).float().cpu().numpy() for c in store])
    np.savez_compressed(f'outputs/stall_chunks/ep{ep}.npz', te=np.stack(te), rec=np.stack(rec), state=np.stack(st), chunks=ch)
    d = np.abs(np.stack(te) - np.stack(rec))
    print(ep, len(ds), '|te-rec| med grip %.2f arm %.2f p90 arm %.2f' % (np.median(d[:, 5]), np.median(d[:, :3].max(1)), np.percentile(d[:, :3].max(1), 90)), flush=True)
