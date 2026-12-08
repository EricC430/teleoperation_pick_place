import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd, glob, pyarrow.parquet as pq
from pathlib import Path
import measure_pan_circle as PC
from measure_link_tilt import ARM_RISER_HEIGHT_M, JOINTS
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # load, z_of, events, fk, meta, FPS, paths

L='data/huggingface/lerobot/'; E=L+'ericc430/'
def m(f):
    x=pd.read_csv(f'episode_meta/{f}.csv',encoding='utf-8-sig').dropna(subset=['episode_index']); x['episode_index']=x.episode_index.astype(int); return x.set_index('episode_index')
SETS=[('human normal+precise',[E+'omx_pick_place_pilot_plastic_bottle_normal_A1',E+'omx_pick_place_pilot_plastic_bottle_precise_A1'],None),
 ('sim96 demo',[L+'sim_dr_bottle_demo_20261121'],None),
 ('11-17 aimfix200k',[E+'rollout_omx_aimfix28_twoobj10_200k_nas1_te-001_plastic_bottle_20261117_184157'],m('rollout_omx_aimfix_cup129_bottle135_aimfix28_twoobj10_200k_nas1_te-001_plastic_bottle_20261117_184157')),
 ('11-18 aimfix300k',[E+'rollout_omx_aimfix28_twoobj10_300k_nas1_te-001_plastic_bottle_20261118_141713'],m('rollout_omx_aimfix28_twoobj10_300k_nas1_te-001_plastic_bottle_20261118_141713')),
 ('12-06 r164s96',[E+'rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411'],m('rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411'))]
T=[0.5,1.0,1.5,2.0,2.5,3.0]
rows=[]
for label,roots,mm in SETS:
  for root in roots:
    ep,a,s=load(root)
    for e in np.unique(ep):
        i=np.flatnonzero(ep==e); A=a[i]; S=s[i]; ev=events(A,S)
        if not ev: continue
        t0=ev[0]['t0']; end=ev[1]['t0'] if len(ev)>1 else len(i)
        if A[t0,5]-A[t0:end,5].min()<10: continue
        z0=z_of(A[t0:t0+1])[0]; r=dict(set=label,ok=(mm.loc[e,'outcome']=='success') if mm is not None else True)
        for tt in T:
            k=t0+int(tt*15); r[f'dz{tt}']=z_of(A[k:k+1])[0]-z0 if k<len(i) else np.nan
            r[f'g{tt}']=A[k,5] if k<len(i) else np.nan
        rows.append(r)
d=pd.DataFrame(rows)
print('commanded height rise (cm) and gripper command at t after close start, medians')
print(' '*28+''.join(f'{t:>12}' for t in T))
for (k,ok),x in d.groupby(['set','ok'],sort=False):
    print(f"{k:20s} {'ok  ' if ok else 'fail'} n={len(x):2d}"+''.join(f"{x[f'dz{t}'].median():+5.1f}/{x[f'g{t}'].median():4.0f} " for t in T))
