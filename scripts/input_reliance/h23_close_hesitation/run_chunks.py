# CPU re-run of r164s96 200k on 12-06 real closed-loop frames; store every raw chunk (unnormalized) + TE output.
import sys, json, numpy as np, torch
from pathlib import Path
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
torch.set_num_threads(8)
FL, WR = "observation.images.front-left", "observation.images.wrist"
ck=Path('data/train/bottle_real164_sim96_1121_augfl_fldrop_p30_w30/checkpoints/200000/pretrained_model')
root='data/huggingface/lerobot/ericc430/rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411'
cfg=PreTrainedConfig.from_pretrained(str(ck)); cfg.temporal_ensemble_coeff=-0.01; cfg.n_action_steps=1; cfg.device='cpu'
policy=get_policy_class('act').from_pretrained(str(ck),config=cfg).eval().to('cpu')
pre,post=make_pre_post_processors(policy.config,pretrained_path=str(ck),preprocessor_overrides={"device_processor":{"device":"cpu"}})
store=[]; orig=policy.predict_action_chunk
def hook(batch,**kw):
    c=orig(batch,**kw); store.append(c.detach().clone()); return c
policy.predict_action_chunk=hook
stop=json.loads(sys.argv[1])  # {ep: last_frame}
for ep,last in stop.items():
    ep=int(ep); out=Path(f'outputs/grip_chunks/ep{ep:02d}.npz')
    if out.exists(): continue
    ds=LeRobotDataset(repo_id=Path(root).name,root=root,episodes=[ep]); T=min(len(ds),last+1)
    policy.reset(); store.clear(); te=[]; rec=[]
    for i in range(T):
        it=ds[i]
        b={"observation.state":it["observation.state"].unsqueeze(0),FL:it[FL].unsqueeze(0),WR:it[WR].unsqueeze(0),"task":[it.get("task","")]}
        with torch.no_grad(): a=post(policy.select_action(pre(b)))
        te.append(a[0].float().numpy()); rec.append(it["action"].numpy())
    ch=np.stack([post(c[0]).float().numpy() for c in store])  # (T,100,6) unnormalized
    np.savez_compressed(out,te=np.stack(te),rec=np.stack(rec),chunks=ch)
    print(ep,T,'grip |te-rec| med',float(np.median(np.abs(np.stack(te)[:,5]-np.stack(rec)[:,5]))),'chunks',ch.shape,flush=True)
