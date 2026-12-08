# lift onset vs close start vs contact. Rules fixed before running:
#  t0 = close start (h18 events: last frame with gripper action >= 75 before the first close)
#  tL = first frame > t0 with z(action)-z(action[t0]) >= 1.0 cm for 5 consecutive frames
#  tc = first frame >= t0 with gripper state - gripper action >= 4 (fingers blocked = contact)
#  early = tL < tc or no contact before tL
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd, glob, pyarrow.parquet as pq
from pathlib import Path
from scipy.stats import spearmanr, mannwhitneyu
import measure_pan_circle as PC
from measure_link_tilt import ARM_RISER_HEIGHT_M, JOINTS
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # load, z_of, events, fk, meta, FPS, paths
L='data/huggingface/lerobot/'; E=L+'ericc430/'
def m(f):
    x=pd.read_csv(f'episode_meta/{f}.csv',encoding='utf-8-sig').dropna(subset=['episode_index']); x['episode_index']=x.episode_index.astype(int); return x.set_index('episode_index')
SETS=[('human normal',E+'omx_pick_place_pilot_plastic_bottle_normal_A1',None),
 ('human precise',E+'omx_pick_place_pilot_plastic_bottle_precise_A1',None),
 ('sim96 demo',L+'sim_dr_bottle_demo_20261121',None),
 ('11-15 mfull200k',E+'rollout_omx_mfull_augfl_fldrop30_200k_nas1_te-001_plastic_bottle_20261115_183543',m('rollout_omx_mfull_cup129_bottle135_augfl_fldrop30_200k_nas1_te-001_plastic_bottle_20261115_183543')),
 ('11-17 aimfix200k',E+'rollout_omx_aimfix28_twoobj10_200k_nas1_te-001_plastic_bottle_20261117_184157',m('rollout_omx_aimfix_cup129_bottle135_aimfix28_twoobj10_200k_nas1_te-001_plastic_bottle_20261117_184157')),
 ('11-18 aimfix300k',E+'rollout_omx_aimfix28_twoobj10_300k_nas1_te-001_plastic_bottle_20261118_141713',m('rollout_omx_aimfix28_twoobj10_300k_nas1_te-001_plastic_bottle_20261118_141713')),
 ('12-06 r164s96',E+'rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411',m('rollout_omx_r164s96_200k_nas1_te-001_plastic_bottle_20261206_205411'))]
rows=[]
for label,root,mm in SETS:
    ep,a,s=load(root)
    for e in np.unique(ep):
        i=np.flatnonzero(ep==e); A=a[i]; S=s[i]; ev=events(A,S)
        if not ev: continue
        t0=ev[0]['t0']; end=ev[1]['t0'] if len(ev)>1 else len(i)
        g=A[:,5]; depth=g[t0]-g[t0:end].min()
        if depth<10: continue
        t90=t0+int(np.argmax(g[t0:end]<g[t0]-0.9*depth))
        za=np.array([z_of(A[k:k+1])[0] for k in range(t0,end)]); up=(za-za[0])>=1.0
        run=np.convolve(up.astype(int),np.ones(5,int),'valid')>=5
        tL=t0+int(np.argmax(run)) if run.any() else None
        gap=S[t0:end,5]-A[t0:end,5]; tc=t0+int(np.argmax(gap>=4)) if (gap>=4).any() else None
        oc=mm.loc[e,'outcome'] if mm is not None else 'demo'
        rows.append(dict(set=label,ep=e,pid=mm.loc[e,'placement_id'] if mm is not None else '',ok=oc in('success','demo'),
          close_s=(t90-t0)/15, lift_s=(tL-t0)/15 if tL else np.nan, contact_s=(tc-t0)/15 if tc else np.nan,
          gst_at_lift=S[tL,5] if tL else np.nan, gact_at_lift=A[tL,5] if tL else np.nan,
          early=(tL is not None) and (tc is None or tL<tc)))
d=pd.DataFrame(rows); d.to_csv('outputs/lift_onset.csv',index=False)
print('set                ok   n  lift_s med[p25,p75]   contact_s med   lift-contact med   grip_st@lift med   early(no contact yet)')
for (k,ok),x in d.groupby(['set','ok'],sort=False):
    lc=(x.lift_s-x.contact_s)
    print(f"{k:18s} {'ok  ' if ok else 'fail'} {len(x):3d}  {x.lift_s.median():4.1f} [{x.lift_s.quantile(.25):.1f},{x.lift_s.quantile(.75):.1f}]   {x.contact_s.median():4.1f} (n={x.contact_s.notna().sum()})   {lc.median():+5.1f}   {x.gst_at_lift.median():5.1f}   {x.early.sum()}/{len(x)}")
print('\nH2 (rollouts): spearman close_s vs grip state at lift')
for k,x in d[~d.set.str.contains('human|sim96')].groupby('set',sort=False):
    y=x.dropna(subset=['lift_s']); r=spearmanr(y.close_s,y.gst_at_lift); print(f"  {k:18s} rho {r.statistic:+.2f} p {r.pvalue:.3f} n {len(y)}")
print('\nH3: lift_s fail vs ok (rollouts pooled)')
R=d[~d.set.str.contains('human|sim96')].dropna(subset=['lift_s'])
print('  fail',R[~R.ok].lift_s.median(),'ok',R[R.ok].lift_s.median(), mannwhitneyu(R[~R.ok].lift_s,R[R.ok].lift_s))
print('\n12-06 per ep'); print(d[d.set=='12-06 r164s96'][['ep','pid','ok','close_s','lift_s','contact_s','gst_at_lift','early']].round(2).to_string(index=False))
