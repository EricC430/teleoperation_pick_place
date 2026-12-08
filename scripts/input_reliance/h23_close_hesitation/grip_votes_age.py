# descriptive, added after the pre-set test: who votes open vs close by member age; spearman mixed vs close_s; figure
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
d=pd.read_csv('outputs/grip_chunks/summary.csv')
print('spearman mixed_frac vs close_s (all 32):',spearmanr(d.mixed_frac,d.close_s))
P=np.load('outputs/grip_chunks/_per.npy',allow_pickle=True).item()
rows=[]
for e,v in P.items():
    ch,t0=v['ch'],v['t0']; ok=bool(d.set_index('ep').loc[e,'ok'])
    for t in range(t0,min(t0+31,len(ch))):
        for s in range(max(0,t-99),t+1):
            rows.append((ok,t-s,ch[s,t-s]))
r=pd.DataFrame(rows,columns=['ok','age','g'])
r['ageb']=pd.cut(r.age,[-1,7,15,30,60,99],labels=['0-7','8-15','16-30','31-60','61-99'])
print('\nwithin close window: share close(<60)/open(>75) by member age (frames since that chunk was made)')
for ok,x in r.groupby('ok'):
    print(' ok' if ok else ' fail', ' '.join(f"{b}:{(y.g<60).mean():.2f}/{(y.g>75).mean():.2f}" for b,y in x.groupby('ageb',observed=True)))
fig,ax=plt.subplots(2,2,figsize=(13,8),sharey=True)
for a,(e,lab) in zip(ax.flat,[(2,'ep2 c3 success, close 2.3 s'),(26,'ep26 c31 fail, close 3.2 s'),(19,'ep19 c23 fail, close 2.7 s'),(16,'ep16 c19 success (cap), close 4.9 s')]):
    v=P[e]; ch,t0=v['ch'],v['t0']; T=len(ch)
    for t in range(max(0,t0-15),min(T,t0+45)):
        s=np.arange(max(0,t-99),t+1); g=ch[s,t-s]; age=t-s
        sc=a.scatter(np.full(len(g),(t-t0)/15),g,c=age,cmap='viridis_r',s=4,vmin=0,vmax=99)
    k=np.arange(max(0,t0-15),min(T,t0+45))
    a.plot((k-t0)/15,v['rec'][k],'r-',lw=2,label='executed (TE)')
    a.axhline(60,ls=':',c='gray'); a.axhline(75,ls=':',c='gray'); a.axvline(0,c='k',lw=.5)
    a.set_title(lab); a.set_xlabel('s from close start'); a.set_ylabel('gripper prediction for this frame')
ax[0,0].legend(loc='lower left'); fig.colorbar(sc,ax=ax,label='member age (frames since its chunk was predicted)')
fig.savefig('outputs/grip_chunks/votes_c3_c31_c23_c19.png',dpi=110,bbox_inches='tight'); print('fig saved')
