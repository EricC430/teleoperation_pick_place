"""real | sim | 50/50 blend, per frame, one mp4 per (ep, cam). usage: make_video6.py <cam F|W> <outdir> <ep>..."""
import os, sys, cv2, numpy as np, av
from pathlib import Path
import compose_replay_ext_video as C
B = Path('/workspace/test_isaaclab/s10_action_track')
t = sys.argv[1]; cam = {'F': 'front-left', 'W': 'wrist'}[t]; out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
C.CAM = cam
for ep in [int(x) for x in sys.argv[3:]]:
    real = list(C.real_frames(B / 'real_ds', ep)); d = B / f'render_{os.environ.get("RTAG","S")}_{t}/cup_ref_cl_ep{ep:02d}_v0' / cam
    frames = []
    for k, r in enumerate(real):
        sp = d / f'frame_{k:05d}.jpg'
        if not sp.exists(): break
        s = cv2.imread(str(sp)); s = cv2.resize(s, (r.shape[1], r.shape[0])) if s.shape[:2] != r.shape[:2] else s
        row = np.hstack([r, s, cv2.addWeighted(r, .5, s, .5, 0)])
        row = cv2.resize(row, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        for col, txt in ((0, 'real'), (1, 'sim'), (2, 'blend')):
            cv2.putText(row, txt, (col * row.shape[1] // 3 + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3); cv2.putText(row, txt, (col * row.shape[1] // 3 + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        cv2.putText(row, f'ep{ep:02d} {cam} frame {k}', (6, row.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3); cv2.putText(row, f'ep{ep:02d} {cam} frame {k}', (6, row.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        frames.append(row)
    fn = out / f'ep{ep:02d}_{cam}_{os.environ.get('RTAG','S')}.mp4'
    con = av.open(str(fn), 'w')
    try: st = con.add_stream('libx264', rate=15); st.options = {'crf': '23'}
    except Exception: st = con.add_stream('mpeg4', rate=15)
    st.width = frames[0].shape[1] // 2 * 2; st.height = frames[0].shape[0] // 2 * 2; st.pix_fmt = 'yuv420p'
    for f in frames:
        for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:st.height, :st.width, ::-1]), format='rgb24')): con.mux(p)
    for p in st.encode(): con.mux(p)
    con.close(); print(fn, len(frames), st.codec_context.name, flush=True)
