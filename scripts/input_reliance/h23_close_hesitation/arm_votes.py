# Rules fixed before running (2026-12-08):
#  dz(member) = FK height of member's arm prediction for frame t - FK height of executed action at t0 (close start)
#  "lift comes from old plans" if in FAIL eps over t0..t0+30: median dz(age>=31) - median dz(age<=15) >= 1 cm AND median dz(age<=15) < 1 cm
#  sanity: FK of reconstructed TE arm vs FK of recorded action, median |diff| <= 0.5 cm
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import measure_pan_circle as PC
from measure_link_tilt import ARM_RISER_HEIGHT_M, JOINTS
fk=lambda v: PC.fk_tip_above_table_cm(dict(zip(JOINTS,v)),ARM_RISER_HEIGHT_M)
d=pd.read_csv('outputs/grip_chunks/summary.csv').set_index('ep')
P=np.load('outputs/grip_chunks/_per.npy',allow_pickle=True).item()
rows=[]; san=[]; figd={}
for e in sorted(P):
    z=np.load(f'outputs/grip_chunks/ep{e:02d}.npz'); ch=z['chunks']; rec=z['rec']; t0=P[e]['t0']; T=len(ch)
    z0=fk(rec[t0]); ok=bool(d.loc[e,'ok']); pts=[]
    for t in range(t0,min(t0+31,T)):
        s=np.arange(max(0,t-99),t+1); M=ch[s,t-s]; w=np.exp(0.01*np.arange(len(s))); w/=w.sum()
        te=(w[:,None]*M).sum(0); san.append(abs(fk(te)-fk(rec[t])))
        for age,m in zip(t-s,M):
            dz=fk(m)-z0; rows.append((e,ok,age,dz)); pts.append((t,age,dz))
    figd[e]=(t0,np.array(pts),np.array([fk(rec[k])-z0 for k in range(t0,min(t0+31,T))]))
print('sanity FK(TE) vs FK(recorded) median |diff| cm:',round(float(np.median(san)),3),'p90',round(float(np.percentile(san,90)),3))
r=pd.DataFrame(rows,columns=['ep','ok','age','dz'])
r['ageb']=pd.cut(r.age,[-1,7,15,30,60,99],labels=['0-7','8-15','16-30','31-60','61-99'])
print('median dz (cm) of member predictions by age, close window t0..t0+2s')
for ok,x in r.groupby('ok'):
    print(' ok  ' if ok else ' fail',' '.join(f"{b}:{y.dz.median():+.1f}" for b,y in x.groupby('ageb',observed=True)))
f=r[~r.ok]; new=f[f.age<=15].dz.median(); old=f[f.age>=31].dz.median()
print(f'RULE fail: old {old:+.2f} new {new:+.2f} diff {old-new:+.2f} -> {"SUPPORTED" if (old-new>=1 and new<1) else "NOT supported"}')
# per-episode old-new
pe=r.groupby(['ep','ok']).apply(lambda x: x[x.age>=31].dz.median()-x[x.age<=15].dz.median()).rename('old_minus_new').reset_index()
print(pe.groupby('ok').old_minus_new.describe()[['count','50%','min','max']].round(2))
fig,ax=plt.subplots(2,2,figsize=(13,8),sharey=True)
for a,(e,lab) in zip(ax.flat,[(2,'ep2 c3 success'),(26,'ep26 c31 fail'),(19,'ep19 c23 fail'),(16,'ep16 c19 success (cap)')]):
    t0,p,ex=figd[e]; sc=a.scatter((p[:,0]-t0)/15,p[:,2],c=p[:,1],cmap='viridis_r',s=4,vmin=0,vmax=99)
    a.plot(np.arange(len(ex))/15,ex,'r-',lw=2,label='executed (TE)'); a.axhline(0,c='k',lw=.5)
    a.set_title(lab); a.set_xlabel('s from close start'); a.set_ylabel('predicted fingertip height - height at close start (cm)')
ax[0,0].legend(); fig.colorbar(sc,ax=ax,label='member age (frames)')
fig.savefig('outputs/grip_chunks/arm_votes_c3_c31_c23_c19.png',dpi=110,bbox_inches='tight'); print('fig saved')
