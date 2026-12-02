# S10 sim 閉環：同時跑多集時每幀慢 10–20 倍 — 2026-12-01

> **性質**：分析（只讀 log，沒有重跑）＋一次批次調度事件紀錄。
> **參與**：陳柏宇（Boyu00，指示寫入、指示改成單路、把訊息轉給其他 session）、Claude（AI，計算、操作）。
> **範圍**：11/30–12/01 的 S10 閉環 log（`sim/physics_replay.py policy=… render_port=…` + `sim/dr_render.py serve=…` + `scripts/s10_policy_server.py`），全部在本機 4090 上跑。

## 結論

1. **一次只跑一集時，room＋木紋場景跟 studio 場景一樣快**（每幀 0.78 秒 vs 0.76 秒）。慢不是場景造成的。`已查證`（log）
2. **同時跑 2 集，每幀中位數 1.57 秒（2 倍）；同時跑 3 集，7–16 秒（10–20 倍）。** 3 路並行的總吞吐量大約是單路的 1/3，比依序跑還慢。`已查證`（log）
3. 原因沒有驗證。推論：每一路包含 2 個 Isaac Sim（渲染端＋物理端）和 1 個模型伺服器，3 路並行時 GPU 顯存是 21.9–23.7 GB（上限 24 GB），可能是顯存或其他資源互相搶。
4. **建議**：S10 閉環一次只跑一集，除非之後量到並行確實比較快。

## 1. 數字

做法：每集的 `cl_<ep>_<tag>.log` 有 `CL frame <k> … <累計秒數>`。每幀秒數 = (最後一行秒數 − 第二行秒數) / 幀數差。開始時間 = 檔案修改時間 − 最後一行秒數。「同時幾集」= 這一集執行期間取 11 個時間點，最多有幾集重疊。log 在另一個 session 的 scratchpad `…/0c2f7d5d-…/scratchpad/cl/`（`/tmp` 底下，重開機會消失）。

| 標籤 | 場景 | 同時幾集 | 集數 | 每幀秒數 中位數（範圍） |
|---|---|---|---|---|
| `sim96_tem001` | studio | 1 | 36 | 0.75（0.72–0.78） |
| `r164s96_tem001` | studio | 1 | 25 | 0.76（0.73–0.89） |
| `r164s96_tem001` | studio | 2 | 11 | 1.57（0.82–13.15） |
| `r164s96room_tem001` | room＋木紋 | 1 | 1 | 0.78 |
| `r164s96room_tem001` | room＋木紋 | 3 | 8 | 7.23（3.91–19.25） |
| `sim96room_tem001` | room＋木紋 | 3 | 2 | 16.36（11.30–16.36） |

兩種場景的渲染模式一樣：`RENDERMODE RealTimePathTracing 64 rt2 True rtptBounces 3`（rs log）。

**限制**：room 單跑只有 1 集；「同時幾集」是從檔案時間推的，不是直接記錄的；GPU 顯存只在 3 路並行時看過兩次（20:40 23.7 GB、22:03 21.9 GB）。

## 2. 批次調度（12/01 晚上）

- 19:39 另一個 session 開 `room_all.sh`：r164s96／sim96 200k，room＋木紋場景（`sim/dr_scene_s10_real_like_room_wood_bottle.json`），3 路並行，共約 70 集。到 23:49 完成 10 集（r164s96 00–03、17、24–26；sim96 12、13）。
- 23:49 使用者指示改成單路：Claude 用 PID 停掉 `room_all.sh` 全部程序、容器裡的 `dr_render`／`physics_replay`，以及 3 個模型伺服器容器。被中斷的是 ep04、ep27（r164s96）和 ep14（sim96），沒有留下結果。
- 23:49:39 有一個新的 `./room_all.sh` 被重新啟動（不是這個 session 開的），會跳過已完成的集數（看 `physics_log.json` 是否存在）。串流 a 在 23:51 印出 "SERVER s10-policy-bottle-a GONE, stop"，原因不明；b、c 兩路繼續跑。這個 session 沒有再停它，改由柏宇把訊息轉給其他 session。
- 12/02 00:30:41 和 00:30:43，`room_seq.sh` 和 `room_single.sh` 各被啟動一份，內容一樣（單一串流 a，r164s96 00–35 再 sim96 00–35），推測是兩個 session 各自照訊息動手。兩份共用容器名 `s10-policy-bottle-a`，後開的那份先 `docker rm -f`，刪掉了前一份的模型伺服器；ep04 兩邊同時寫，log 交錯。
- 00:37 柏宇指示保留 `room_seq.sh`。因為伺服器已經是 `room_single.sh` 的，只停後者 `room_seq.sh` 也會在下一集停掉，所以兩份都停，用同一支 `room_seq.sh` 重開一份（單路）。ep04 沒有 `physics_log.json`，重跑時 `run_cl4.sh` 會先清掉資料夾。
- 12/02 06:28 room 批次跑完（兩個模型各 36/36 有 `physics_log.json`），結果見 [`2026-12-02_s10_bottle_closed_loop.md`](2026-12-02_s10_bottle_closed_loop.md)。單路實跑 61 集（r164s96 27、sim96 34；其餘已完成跳過），00:37–06:28 約 5.9 小時，平均每集約 5.8 分鐘。
- 06:30–09:59 接著跑 r164s96 100k（studio，36 集，單路），結果見 [`2026-12-02_s10_r164s96_100k.md`](2026-12-02_s10_r164s96_100k.md)。

**下次避免**：多個 session 同時管同一批 GPU 工作，會互相停掉、重開、刪容器。一批工作只由一個 session 負責；要改時告訴那個 session，不要由別的 session 直接動手。

## 3. 未完成

1. 並行變慢的原因（顯存、PCIe、CPU 或 RTX 排程），沒有量。
