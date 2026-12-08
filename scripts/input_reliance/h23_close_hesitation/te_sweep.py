import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
import measure_pan_circle as PC
from measure_link_tilt import ARM_RISER_HEIGHT_M, JOINTS
fk=lambda v: PC.fk_tip_above_table_cm(dict(zip(JOINTS,v)),ARM_RISER_HEIGHT_M)
d=pd.read_csv('outputs/grip_chunks/summary.csv').set_index('ep'); d['hes']=d.mixed_frac>=0.5
P=np.load('outputs/grip_chunks/_per.npy',allow_pickle=True).item()
def cmd(ch,t,c,newest_k=None):
    s=np.arange(max(0,t-99),t+1)
    if newest_k is not None: s=s[-newest_k:]
    M=ch[s,t-s]; w=np.exp(-c*np.arange(len(s))); return (w[:,None]*M).sum(0)/w.sum()
CF=[('+0.01',0.01,None),('-0.01 (used)',-0.01,None),('-0.03',-0.03,None),('-0.05',-0.05,None),('-0.1',-0.1,None),('newest only',0,1)]
rows=[]
for e in sorted(P):
    ch=np.load(f'outputs/grip_chunks/ep{e:02d}.npz')['chunks']; t0=P[e]['t0']; T=len(ch)
    for lab,c,k in CF:
        U=np.array([cmd(ch,t,c,k) for t in range(max(0,t0-30),T)]); off=t0-max(0,t0-30)
        z0=fk(U[off]); g=U[off:,5]; hit=np.flatnonzero(g<60)
        t60=hit[0]/15 if len(hit) else np.nan; dz=fk(U[off+hit[0]])-z0 if len(hit) else fk(U[-1])-z0
        rows.append(dict(ep=e,hes=d.loc[e,'hes'],coeff=lab,t60=t60,dz_at60=dz,closed=len(hit)>0))
r=pd.DataFrame(rows)
print('per coeff: hesitant(9) / not(23): median time to gripper<60 from recorded close start (s), median arm rise at that moment (cm), #eps that never reach <60 in the window')
for lab,_,_ in CF:
    x=r[r.coeff==lab]; h=x[x.hes]; n=x[~x.hes]
    print(f"{lab:13s} hes t60 {h.t60.median():4.2f}s dz {h.dz_at60.median():+4.1f}cm never {int((~h.closed).sum())} | not t60 {n.t60.median():4.2f}s dz {n.dz_at60.median():+4.1f}cm never {int((~n.closed).sum())}")
