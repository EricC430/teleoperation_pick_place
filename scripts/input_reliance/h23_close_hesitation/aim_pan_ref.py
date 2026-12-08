# Rules fixed before running (2026-12-08): see chat. ref pan = median pan(state) at close start t0 of SUCCESS eps of 11-15/11-17/11-18 at the same placement.
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd, glob, pyarrow.parquet as pq
from pathlib import Path
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # load, z_of, events, fk, meta, FPS, paths
E='data/huggingface/lerobot/ericc430/'
def m(f):
    x=pd.read_csv(f'episode_meta/{f}.csv',encoding='utf-8-sig').dropna(subset=['episode_index']); x['episode_index']=x.episode_index.astype(int); return x.set_index('episode_index')
REF=[(E+'rollout_omx_mfull_augfl_fldrop30_200k_nas1_te-001_plastic_bottle_20261115_183543','rollout_omx_mfull_cup129_bottle135_augfl_fldrop30_200k_nas1_te-001_plastic_bottle_20261115_183543'),
 (E+'rollout_omx_aimfix28_twoobj10_200k_nas1_te-001_plastic_bottle_20261117_184157','rollout_omx_aimfix_cup129_bottle135_aimfix28_twoobj10_200k_nas1_te-001_plastic_bottle_20261117_184157'),
 (E+'rollout_omx_aimfix28_twoobj10_300k_nas1_te-001_plastic_bottle_20261118_141713','rollout_omx_aimfix28_twoobj10_300k_nas1_te-001_plastic_bottle_20261118_141713')]
ref={}
for root,mf in REF:
    mm=m(mf); ep,a,s=load(root)
    for e in np.unique(ep):
        if e not in mm.index or mm.loc[e,'outcome']!='success': continue
        i=np.flatnonzero(ep==e); ev=events(a[i],s[i])
        if ev: ref.setdefault(mm.loc[e,'placement_id'],[]).append(s[i][ev[0]['t0'],0])
pl=pd.read_csv('configs/placements/bottle_eval-close_20261115.csv').set_index('placement_id')
d=pd.read_csv('outputs/grip_chunks/summary.csv').set_index('ep')
meta=m('rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411')
P=np.load('outputs/grip_chunks/_per.npy',allow_pickle=True).item()
rows=[]
for e in sorted(P):
    pid=d.loc[e,'pid']; z=np.load(f'outputs/grip_chunks/ep{e:02d}.npz'); ch=z['chunks']; t0=P[e]['t0']; T=len(ch)
    rec=z['rec']
    # state pan at t0 from dataset
    ref_p=np.median(ref[pid]) if pid in ref else np.nan; nref=len(ref.get(pid,[]))
    pan0=rec[t0,0]; e0=pan0-ref_p
    dn=[];dx=[]
    for t in range(t0,min(t0+31,T)):
        s=np.arange(max(0,t-15),t+1); dn.append(np.median(ch[s,t-s,0])-pan0)
    dexec=rec[min(t0+30,T-1),0]-pan0
    rows.append(dict(ep=e,pid=pid,ok=bool(d.loc[e,'ok']),note=str(meta.loc[e,'notes']) if 'notes' in meta.columns else '',nref=nref,e0=e0,
       new_dpan_med=np.median(dn),ratio=-np.median(dn)/e0 if abs(e0)>0 else np.nan,exec_dpan_2s=dexec,exec_ratio=-dexec/e0 if abs(e0)>0 else np.nan))
r=pd.DataFrame(rows)
print('placement csv columns:',list(pl.columns)[:12])
left=r[r.note.str.contains('左',na=False)]
print('sanity, "aim left" eps e0 signs:',left[['ep','pid','e0']].round(2).values.tolist())
f=r[(~r.ok)&(r.e0.abs()>=1)]
print(f'\nFAIL |e0|>=1: n={len(f)} ratio median {f.ratio.median():.2f}, positive {int((f.ratio>0).sum())}/{len(f)}; executed-pan ratio median {f.exec_ratio.median():.2f}')
o=r[(r.ok)&(r.e0.abs()>=1)]
print(f'OK   |e0|>=1: n={len(o)} ratio median {o.ratio.median():.2f}, positive {int((o.ratio>0).sum())}/{len(o)}')
print(r.round(2).to_string(index=False))
r.to_csv('outputs/grip_chunks/aim_summary.csv',index=False)
