# Why do stalled chunks start moving after 57-77 steps when carton demo pauses have median 3.4 s?
# Same rule as analyze.py on both sides. onset(t) = first k < 100 with max|arm[t+k]-arm[t]| >= 5 or grip[t+k] < 60 (100 = none).
# paused frame: next 30 arm commands within 3 of the current one and grip >= 60.
# A: true onset on all paused demo frames. B: true onset on paused demo frames near each rollout stall pose (arm within 10).
# C: model's predicted onset on demo frames near those poses, paired with the true onset of the same frame.
import numpy as np, torch
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
name = 'sim_oracle_carton_20261212'
ds = LeRobotDataset(repo_id=name, root='data/huggingface/lerobot/' + name)
hf = ds.hf_dataset.with_format('numpy')
A = np.stack(hf['action']); E = np.asarray(hf['episode_index'])
P, O, IDX = [], [], []
for ep in np.unique(E):
    ix = np.where(E == ep)[0]; a = A[ix]
    for t in range(len(a) - 30):
        if a[t, 5] < 60 or np.abs(a[t:t+31, :3] - a[t, :3]).max() >= 3: continue
        f = a[t:t+100]; m = (np.abs(f[:, :3] - a[t, :3]).max(1) >= 5) | (f[:, 5] < 60)
        P.append(a[t, :3]); O.append(int(np.argmax(m)) if m.any() else 100); IDX.append(int(ix[t]))
P, O, IDX = np.array(P), np.array(O), np.array(IDX)
q = lambda x: np.percentile(x, [25, 50, 75, 90]).astype(int).tolist()
print('A all paused demo frames', len(O), 'true onset p25/50/75/90', q(O))
near = []
for ep in range(5):
    z = np.load(f'outputs/stall_chunks/ep{ep}.npz'); rec = z['rec']
    s = [t for t in range(100, len(rec) - 30) if np.abs(rec[t:t+31, :3] - rec[t, :3]).max() < 3]
    pose = np.median(rec[s][:, :3], 0); d = np.abs(P - pose).max(1); sel = np.where(d < 10)[0]; near += sel.tolist()
    print(f'B ep{ep} pose {np.round(pose,1).tolist()} near demo frames {len(sel)} true onset {q(O[sel]) if len(sel) else None} (closest {d.min():.1f})')
near = np.unique(near)
if len(near):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    ck = 'data/train/bottle_real164_sim96_carton_1212_augfl_fldrop_p30_w30/checkpoints/400000/pretrained_model'
    cfg = PreTrainedConfig.from_pretrained(ck); cfg.device = 'cuda'; cfg.pretrained_backbone_weights = None
    pol = get_policy_class('act').from_pretrained(ck, config=cfg).eval().to('cuda')
    pre, post = make_pre_post_processors(pol.config, pretrained_path=ck, preprocessor_overrides={"device_processor": {"device": "cuda"}})
    pick = np.random.default_rng(0).choice(near, min(600, len(near)), replace=False)
    pred, true = [], []
    for j in pick:
        it = ds[int(IDX[j])]
        b = {k: it[k].unsqueeze(0) for k in ('observation.state', 'observation.images.front-left', 'observation.images.wrist')}
        b['task'] = [it.get('task', '')]
        with torch.no_grad(): c = post(pol.predict_action_chunk(pre(b))[0]).float().cpu().numpy()
        cur = A[IDX[j]]; m = (np.abs(c[:, :3] - cur[:3]).max(1) >= 5) | (c[:, 5] < 60)
        pred.append(int(np.argmax(m)) if m.any() else 100); true.append(O[j])
    pred, true = np.array(pred), np.array(true)
    print('C n', len(pred), 'true', q(true), 'pred', q(pred), 'pred-true p25/50/75/90', q(pred - true))
    for lo, hi in ((0, 15), (15, 30), (30, 45), (45, 70), (70, 101)):
        k = (true >= lo) & (true < hi)
        if k.sum(): print(f'   true onset {lo}-{hi}: n {k.sum()} pred median {int(np.median(pred[k]))}')
