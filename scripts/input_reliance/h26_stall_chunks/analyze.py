# Criteria fixed before running (2026-12-17). Displacement is relative to the recorded command at t, arm = pan/lift/elbow.
# stall frame: t >= 100 and recorded arm command changes < 3 over the next 30 frames.
# newest chunk at a stall frame: FLAT = arm moves < 5 over 100 steps and grip never < 60;
# PAUSE = first 30 steps < 5, later >= 5 or closes; NOW = >= 5 within the first 30 steps.
import numpy as np
for ep in range(5):
    z = np.load(f'outputs/stall_chunks/ep{ep}.npz'); ch, rec, te = z['chunks'], z['rec'], z['te']; T = len(rec)
    idx = [t for t in range(100, T - 30) if np.abs(rec[t:t+31, :3] - rec[t, :3]).max() < 3]
    cnt = {'FLAT': 0, 'PAUSE': 0, 'NOW': 0}; mx, m30, gmin = [], [], []
    for t in idx:
        d = np.abs(ch[t][:, :3] - rec[t, :3]).max(1); g = ch[t][:, 5]
        k = 'NOW' if d[:30].max() >= 5 else ('FLAT' if d.max() < 5 and g.min() >= 60 else 'PAUSE')
        cnt[k] += 1; mx.append(d.max()); m30.append(d[:30].max()); gmin.append(g.min())
    repro = np.abs(te - rec)[idx, :3].max(1)
    print(f'ep{ep} stall {len(idx)}/{T} first t={idx[0] if idx else None} {cnt} | chunk max move med {np.median(mx):.1f} first30 {np.median(m30):.1f} grip min med {np.median(gmin):.1f} | repro err on stall med {np.median(repro):.2f}')
    for t in idx[len(idx)//2:][:1]:
        print('   t=%d pan/lift/elbow/grip rec' % t, np.round(rec[t][[0,1,2,5]],1))
        for k in (0, 15, 30, 45, 60, 80, 99): print('     k=%2d  d=' % k, np.round(ch[t][k, :3] - rec[t, :3], 1), 'grip', round(float(ch[t][k, 5]), 1))

# Added after seeing the result above (descriptive): when does the newest chunk start to move, and what share of the
# TE -0.01 weight belongs to members at least that old (assuming identical chunks every frame).
print('--- onset of movement in the newest chunk on stall frames')
w = np.exp(-0.01 * np.arange(100)); w /= w.sum()      # index = member age
for ep in range(5):
    z = np.load(f'outputs/stall_chunks/ep{ep}.npz'); ch, rec = z['chunks'], z['rec']
    on = []
    for t in range(100, len(rec) - 30):
        if np.abs(rec[t:t+31, :3] - rec[t, :3]).max() >= 3: continue
        m = (np.abs(ch[t][:, :3] - rec[t, :3]).max(1) >= 5) | (ch[t][:, 5] < 60)
        on.append(int(np.argmax(m)) if m.any() else 100)
    q = np.percentile(on, [25, 50, 75]).astype(int)
    print(f'ep{ep} onset step p25/50/75 {q.tolist()}  weight of members that old (median onset): {w[q[1]:].sum():.2f}')
