# Chunk onset on the 12-15 sim carton closed loop (300k, room+wood scene, TE -0.01), episodes that never closed
# (commanded grip never < 59: it starts at ~59.6, so h26's < 60 cannot be used; here closing = grip < 57, stall frames need grip >= 62). Uses the saved model_in jpgs and state_pos; action_pos is the command that was run.
# Same definitions as analyze.py: stall frame t >= 100, next 30 arm commands within 3; onset = first k with arm >= 5 or grip < 57.
import json, numpy as np, torch, cv2, os
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
ck = 'data/train/bottle_real164_sim96_carton_1212_augfl_fldrop_p30_w30/checkpoints/300000/pretrained_model'
cfg = PreTrainedConfig.from_pretrained(ck); cfg.device = 'cuda'; cfg.pretrained_backbone_weights = None
pol = get_policy_class('act').from_pretrained(ck, config=cfg).eval().to('cuda')
pre, post = make_pre_post_processors(pol.config, pretrained_path=ck, preprocessor_overrides={"device_processor": {"device": "cuda"}})
def img(p): return torch.from_numpy(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None] / 255
closed = 0; ALL = []
for ep in range(36):
    d = f'/meas/cl_ep{ep:02d}/cl_c1212k300room_1_tem001'
    log = json.load(open(d + '/physics_log.json'))['log']
    st = np.array([r['state_pos'] for r in log]); ac = np.array([r['action_pos'] for r in log]); T = len(log)
    if ac[:, 5].min() < 59: closed += 1; continue
    s = [t for t in range(100, T - 30) if ac[t, 5] >= 62 and np.abs(ac[t:t+31, :3] - ac[t, :3]).max() < 3]
    on, err = [], []
    for t in s[::3]:
        b = {'observation.state': torch.tensor(st[t], dtype=torch.float32)[None], 'observation.images.front-left': img(f'{d}/model_in/front-left/frame_{t:05d}.jpg'),
             'observation.images.wrist': img(f'{d}/model_in/wrist/frame_{t:05d}.jpg'), 'task': ['']}
        with torch.no_grad(): c = post(pol.predict_action_chunk(pre(b))[0]).float().cpu().numpy()
        m = (np.abs(c[:, :3] - ac[t, :3]).max(1) >= 5) | (c[:, 5] < 57)
        on.append(int(np.argmax(m)) if m.any() else 100); err.append(np.abs(c[0, :3] - ac[t, :3]).max())
    ALL += on
    q = np.percentile(on, [25, 50, 75]).astype(int).tolist() if on else None
    print(f'ep{ep:02d} never closed, stall frames {len(s)}/{T}, onset p25/50/75 {q}, none-within-100 {np.mean(np.array(on)==100) if on else 0:.2f}, |chunk0-cmd| med {np.median(err) if err else 0:.1f}')
a = np.array(ALL); w = np.exp(-0.01 * np.arange(100)); w /= w.sum(); md = int(np.median(a))
print(f'episodes that closed {closed}; all stall frames onset p25/50/75/90 {np.percentile(a,[25,50,75,90]).astype(int).tolist()} weight old enough at median {w[md:].sum():.2f}')
