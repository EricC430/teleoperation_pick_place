# Rules fixed before looking (2026-12-08):
#  members of frame t = chunk[s][t-s] for s in [t-99, t]; TE weight of the j-th oldest member = exp(0.01*j) (coeff -0.01)
#  vote 'close' = gripper < 60, 'open' = > 75 (open ~87, body grasp ~59)
#  mixed frame = weighted share close >= 0.2 AND open >= 0.2
#  window = close start t0 .. t0+30 frames (2 s)
#  "有閉有開" supported if fail eps have a higher mixed-frame fraction than ok eps, Mann-Whitney p < 0.05
#  sanity: reconstructed TE gripper vs recorded action, median |diff| <= 1, else stop
import numpy as np, pandas as pd, glob
from scipy.stats import mannwhitneyu
q=pd.read_csv('outputs/q3b_1206.csv'); q=q[(q.set=='12-06 r164s96')&q.t0.notna()].set_index('ep')
rows=[]; per={}
for f in sorted(glob.glob('outputs/grip_chunks/ep*.npz')):
    e=int(f[-6:-4]); z=np.load(f); ch=z['chunks'][:,:,5]; rec=z['rec'][:,5]; T=len(ch)
    te=np.full(T,np.nan); stats=[]
    for t in range(T):
        s=np.arange(max(0,t-99),t+1); v=ch[s,t-s]; w=np.exp(0.01*np.arange(len(v)))
        w=w/w.sum(); te[t]=(w*v).sum()
        stats.append(((w*(v<60)).sum(),(w*(v>75)).sum(),np.sqrt((w*(v-te[t])**2).sum()),v.min(),v.max()))
    S=np.array(stats); t0=int(q.loc[e,'t0']); W=slice(t0,min(t0+31,T))
    pc,po,sd=S[W,0],S[W,1],S[W,2]; mixed=(pc>=0.2)&(po>=0.2)
    per[e]=dict(S=S,te=te,rec=rec,ch=ch,t0=t0)
    rows.append(dict(ep=e,pid=q.loc[e,'pid'],ok=bool(q.loc[e,'ok']),close_s=q.loc[e,'close_s'],
        recon_err=np.median(np.abs(te-rec)),mixed_frac=mixed.mean(),sd_med=np.median(sd),
        p_close_2s=pc[-1],p_open_2s=po[-1],p_close_1s=pc[15],p_open_1s=po[15]))
d=pd.DataFrame(rows); d.to_csv('outputs/grip_chunks/summary.csv',index=False)
print('sanity: reconstructed TE gripper vs recorded, median over eps of median |diff|:',round(d.recon_err.median(),3),' max',round(d.recon_err.max(),3))
for ok,x in d.groupby('ok'):
    print(f"{'ok  ' if ok else 'fail'} n={len(x):2d} mixed-frame frac med {x.mixed_frac.median():.2f} (mean {x.mixed_frac.mean():.2f})  member sd med {x.sd_med.median():.1f}  "
          f"@1s close/open {x.p_close_1s.median():.2f}/{x.p_open_1s.median():.2f}  @2s close/open {x.p_close_2s.median():.2f}/{x.p_open_2s.median():.2f}")
print('Mann-Whitney mixed_frac fail>ok:',mannwhitneyu(d[~d.ok].mixed_frac,d[d.ok].mixed_frac,alternative='greater'))
print(d.round(2).sort_values(['ok','ep']).to_string(index=False))
np.save('outputs/grip_chunks/_per.npy',{k:{kk:vv for kk,vv in v.items()} for k,v in per.items()},allow_pickle=True)
