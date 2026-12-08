# h23 — r164s96 200k: why the arm lifts before the gripper has closed (2026-12-08)

Notes and numbers: `docs/worklog/2026-12-08_r164s96_close_hesitation.md`. Run everything from the repo root inside the
`lerobot-dev` container (the repo `.venv` is empty), e.g.

    docker exec -w /workspace lerobot-dev python scripts/input_reliance/h23_close_hesitation/<file>.py

Data needed locally: `data/huggingface/lerobot/ericc430/<rollout datasets>` (12-06 from the Hub, 11-15/11-17/11-18 already
there), human `plastic_bottle_normal_A1` / `precise_A1`, `sim_dr_bottle_demo_20261121`, and the r164s96 checkpoint
`data/train/bottle_real164_sim96_1121_augfl_fldrop_p30_w30/checkpoints/200000`.

| order | file | what | writes |
|---|---|---|---|
| 1 | `q3b_rise.py` | h18 Q3b (close time t0→90 %, FK rise) on 12-06 + humans + sim96 + 11-15/17/18 | `outputs/q3b_1206.csv` |
| 2 | `lift_onset.py` | lift onset vs contact (rules in the header) | `outputs/lift_onset.csv` |
| 3 | `rise_by_time.py` | commanded rise and gripper command at fixed times after close start (descriptive) | stdout |
| 4 | `run_chunks.py '<json {ep: last_frame}>'` | CPU re-run of the policy on the 12-06 frames, stores every raw chunk (≈ 70 s / episode). The JSON is `outputs/grip_chunks/stop.json` = t0 + close time + 30 frames per episode, from step 1 | `outputs/grip_chunks/epNN.npz` |
| 5 | `grip_votes.py` | gripper "votes" of the TE members (pre-set rule in the header) | `summary.csv`, `_per.npy` |
| 6 | `grip_votes_age.py` | votes by member age + figure (descriptive) | `votes_c3_c31_c23_c19.png` |
| 7 | `arm_votes.py` | arm height of the members by age (pre-set rule in the header) | `arm_votes_c3_c31_c23_c19.png` |
| 8 | `te_sweep.py` | open-loop TE coefficient sweep on the stored chunks | stdout |
| — | `aim_pan_ref.py` | lateral aim from other runs' successful pan: **sanity check failed, not used** | `aim_summary.csv` |

`common.py` holds verbatim copies of h18's `load` / `z_of` / `events` (h18 itself cannot be imported on Linux).
