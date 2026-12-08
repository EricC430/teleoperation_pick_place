# h18 Q3b (close time t0->90% depth, FK rise over it) extended to 12-06 r164s96 + sim96 demos. Same definitions as h18.
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # load, z_of, events, fk, meta, FPS, paths
import common as H
import numpy as np, pandas as pd
from pathlib import Path
L='data/huggingface/lerobot/'; E=L+'ericc430/'
def m(f): 
    x=pd.read_csv(f'episode_meta/{f}.csv',encoding='utf-8-sig').dropna(subset=['episode_index']); x['episode_index']=x.episode_index.astype(int); return x.set_index('episode_index')
SETS=[('human normal',E+'omx_pick_place_pilot_plastic_bottle_normal_A1',None),
 ('human precise',E+'omx_pick_place_pilot_plastic_bottle_precise_A1',None),
 ('sim96 demo 1121',L+'sim_dr_bottle_demo_20261121',None),
 ('11-15 mfull200k',E+'rollout_omx_mfull_augfl_fldrop30_200k_nas1_te-001_plastic_bottle_20261115_183543',m('rollout_omx_mfull_cup129_bottle135_augfl_fldrop30_200k_nas1_te-001_plastic_bottle_20261115_183543')),
 ('11-17 aimfix200k',E+'rollout_omx_aimfix28_twoobj10_200k_nas1_te-001_plastic_bottle_20261117_184157',m('rollout_omx_aimfix_cup129_bottle135_aimfix28_twoobj10_200k_nas1_te-001_plastic_bottle_20261117_184157')),
 ('11-18 aimfix300k',E+'rollout_omx_aimfix28_twoobj10_300k_nas1_te-001_plastic_bottle_20261118_141713',m('rollout_omx_aimfix28_twoobj10_300k_nas1_te-001_plastic_bottle_20261118_141713')),
 ('12-06 r164s96',E+'rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411',m('rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411'))]
rows=[]
for label,root,mm in SETS:
    ep,a,s=H.load(root)
    for e in np.unique(ep):
        i=np.flatnonzero(ep==e); ev=H.events(a[i],s[i])
        if not ev: rows.append(dict(set=label,ep=e,ok=None,pid=mm.loc[e,'placement_id'] if mm is not None else '',noclose=True)); continue
        t0,t1=ev[0]['t0'],ev[0]['t1']; end=ev[1]['t0'] if len(ev)>1 else len(i)
        g=a[i,5]; depth=g[t0]-g[t0:end].min()
        if depth<10: continue
        t90=t0+int(np.argmax(g[t0:end]<g[t0]-0.9*depth))
        z=H.z_of(s[i[[t0,t90]]]); dg=np.diff(g[t0:t1+1])
        oc=mm.loc[e,'outcome'] if mm is not None else 'demo'
        rows.append(dict(set=label,ep=e,pid=mm.loc[e,'placement_id'] if mm is not None else '',ok=oc in('success','demo'),
            mech=mm.loc[e,'mechanism'] if mm is not None else '',t0=t0,close_s=(t90-t0)/H.FPS,dz=z[1]-z[0],
            dlift=s[i[t90],1]-s[i[t0],1],dflex=s[i[t90],3]-s[i[t0],3],delb=s[i[t90],2]-s[i[t0],2],reopen=dg[dg>0].sum(),nev=len(ev)))
d=pd.DataFrame(rows); d.to_csv('outputs/q3b_1206.csv',index=False)
for (k,ok),g in d[d.ok.notna()].groupby(['set','ok'],sort=False):
    print(f"{k:18s} {'ok  ' if ok else 'fail'} n={len(g):2d} close {g.close_s.median():4.1f}s (p25 {g.close_s.quantile(.25):.1f} p75 {g.close_s.quantile(.75):.1f})  dz {g.dz.median():+5.1f} cm (p75 {g.dz.quantile(.75):+.1f})  frac dz>=3: {(g.dz>=3).mean():.2f}")
print(d[d.get('noclose',False)==True][['set','ep','pid']] if 'noclose' in d else '')
x=d[d.set=='12-06 r164s96'].sort_values('ep')
print(x[['ep','pid','ok','mech','t0','close_s','dz','dlift','delb','dflex','reopen','nev']].round(2).to_string(index=False))
