# S10 B 段：ACT 接上 sim 閉環（紙杯 10/16 模型）與 sim 畫面分布診斷 — 2026-11-30

> **性質**：分析／實作（Isaac Sim + lerobot 兩個容器，本機 4090）。
> **參與**：EricC430（指示：先接閉環、固定一組最像實機的場景、跑其餘集數、設計方法釐清是否為畫面分布差異）、Claude（AI，實作與分析）。
> **範圍**：模型 fldrop30-augfl 100k（`aebc8680b965`，只用實機資料訓練），10/16 15:20 實機閉環的 11 集（主六集 ep00/05/12/18/25/30 + EricC430 手標杯位五集 ep06/08/16/26/35）。A 段（action 重播）見 [`2026-11-07_action_tracking.md`](2026-11-07_action_tracking.md)。
> **單位**：action／state 是 LeRobot `.pos`，1 單位 = 1.8°（`sim/joint_mapping.py`）。

## 結論

1. **閉環接通、資料流沒錯**：實機 ep00 229 幀經 socket 送進模型伺服器，與直接呼叫模型逐值相同（最大差 0）；state 正反換算最大差 0（`scripts/s10_policy_server_check.py`）。`已查證`
2. **E 場景下 11 集閉環都沒夾到**：每 30 步推論（10/16 實機設定）11/11 整集停在 HOME（lift 最大值 = 起始值）；temporal ensembling 0.01 11/11 沒閉夾爪、杯子位移 0，lift 最多到 −54（ep26），沒有一集真的出發。實機 11 集中 10 集成功。`已查證`
3. **原因是 sim 前視畫面讓模型在 HOME 不出發**（離線、成對畫面）：只換前視為 sim，HOME 幀出發 0/11 集；實機畫面 6/11。sim 前視在模型自己的影像特徵裡 100% 落在訓練分布外。`已查證`（離線）；閉環中的因果還沒直接驗證。
4. **前視的背景與手臂／杯子外觀都有份**：sim 手臂＋杯子貼回實機背景只恢復 2/11（推論：E 場景手臂缺實機的電路板、線材）。手腕的 sim 畫面反而讓模型更常出發（10/11），不是卡住的原因。
5. **實機畫面在 HOME 也不穩**：11 集中 5 集在 HOME 的每一幀用實機輸入重算都不出發，但實機都出發了。與「錄下畫面重算 vs 實機當下 action 差 0.8 單位」同一個未解問題。`未確認`

## 1. 做了什麼

| 項目 | 檔案 |
|---|---|
| 模型伺服器（lerobot 容器，host network）：sim 角度→state、`select_action`（chunk 或 temporal ensembling 由模型本身處理）、action→sim 目標 | `scripts/s10_policy_server.py` |
| 物理端 `policy=<host:port>`：伺服模型同 A 段（act_lag、act_bias_deg、grip_lag 1.25、vel_ff、start_ramp_steps 300）；影像延遲取整：前視 3 幀、手腕 1 幀 | `sim/physics_replay.py` |
| 渲染端 `serve=<port>`：現行 `dr_render.py` 場景建一次，物理端每幀傳連桿＋杯位姿，回傳兩相機畫面 | `sim/dr_render.py`；物理端 `render_port=` |
| 固定場景 E（最像實機的一組） | `sim/dr_scene_s10_real_like.json`（`override_file=`） |
| 資料流檢查 | `scripts/s10_policy_server_check.py` |
| 並排影片（實機｜sim 模型輸入） | `scripts/s10_closed_loop_video.py` |
| 離線比對（R／S／單相機替換） | `scripts/s10_offline_policy_compare.py` |
| 畫面分布診斷 | `scripts/s10_image_gap_diag.py`；HOME 決策 `outputs/s10_image_gap/home_chunks.py` |

**更正（同日）**：最早一版閉環接到 `physics_replay.py` 內建的舊渲染（白手臂、素色桌、固定 dome 600），不是現行 `dr_render` 場景；EricC430 指出後改為 `serve` 模式，舊結果作廢（`outputs/s10_closed_loop/superseded_plain_scene/`）。內建渲染在 docstring 標為舊版，不可當模型輸入。
**更正（同日）**：離線比對最早報告的數字寫成「度」，實為 `.pos` 單位（×1.8 才是度）。

### 場景 E 怎麼選

6 組候選渲染 ep00 第 0／100 幀與實機並排（`outputs/s10_closed_loop/scene_candidates.jpg`）。E：studio `photo_studio_01` HDRI、素色地面（實機桌面前視 sRGB 0.754/0.652/0.583 轉 linear）、黑手臂、`real_cup`（白底＋下方 0.45 咖啡色帶，在第 0 幀杯子裁切上量；咖啡豆印花沒做）、淺色底座、綠色桶內襯、曝光目標 141（實機前視第 0 幀灰階平均）、無道具、無太陽。**做不到**：牆、窗簾、金屬架、泡棉（`dr_render` 11/05 起無房間模式）；底座形狀是猜的。

## 2. 閉環結果（11 集，場景 E）

| 設定 | 出發 | 閉夾爪 | 杯子位移 |
|---|---|---|---|
| n_action_steps 30 | 0/11（lift 全程 = 起始值） | 0/11 | 0 |
| temporal ensembling 0.01 | 0/11 真的出發；lift 最大 −54（ep26）～ −66.6 | 0/11（夾爪最小 59.2） | 0 |

一集約 3 分鐘（模型＋物理＋渲染三個行程）。影片：`outputs/s10_closed_loop/ep00_E_nas30.mp4`、`ep00_E_te01.mp4`（未看過全片）。路徑：`~/isaaclab_volume/s10_action_track/meas/cl_epNN/cl_E_{nas30,te01}/`（`physics_log.json`、`model_in/`）。

## 3. 畫面分布診斷（離線、成對）

E 場景照 action 重播姿態渲染 11 集（每 2 幀，含遮罩：手臂 1、杯 2），sim 第 t 幀對實機第 t 幀。

**特徵距離**：ACT 自己的 ResNet-18 backbone（layer4，經模型影像正規化）空間平均成 512 維；一幀的距離 = 到 1500 幀訓練畫面最近 10 個的平均 cosine 距離；門檻 = 實機閉環畫面距離的 p95（前視 0.078、手腕 0.156）。

**HOME 決策**：只取實機 action 尚未離開 HOME 的幀（各集第 0 到 12–20 幀，每 2 幀），用實機 state，看預測 chunk 第 29 步的 lift 是否離開 HOME（約 −66）。

| 畫面 | 前視 OOD | 手腕 OOD | 動作差（夾取前，中位） | HOME 出發集數 |
|---|---|---|---|---|
| 實機＋實機 | 0.05 | 0.05 | 0 | 6/11 |
| sim＋sim | 1.00 | 0.69 | 11.6 | 0/11 |
| 只前視 sim | 1.00 | 0.05 | 3.3 | 0/11 |
| 只手腕 sim | 0.05 | 0.69 | 3.5 | 10/11 |
| 前視：sim 手臂杯＋實機背景 | 0.40 | 0.05 | 1.7 | 2/11 |
| 前視：實機手臂杯＋sim 背景 | 1.00 | 0.05 | 2.7 | — |
| 手腕：sim 手臂杯＋實機背景 | 0.05 | 0.43 | 1.3 | 與實機同 |
| 實機調暗 15%、對比 +15% | 0.03 | 0.09 | 0.65 | — |
| 實機模糊 σ1.5 | 1.00 | 0.06 | 1.7 | — |
| 實機晚一幀 | 0.05 | 0.05 | 0.73 | — |

- 遮罩外擴 6 px（action 重播的手臂疊合差 4–5 px）；合成邊緣有接縫，「sim 手臂杯＋實機背景」也帶著遮罩沒蓋到的實機手臂／線材。
- 模糊也 100% OOD 但動作只偏 1.7：OOD 比例不能單獨判斷，要配動作差與 HOME 決策一起看。
- 訓練時影像增強只有前視 RandomAffine（±2°、平移 5%），沒有色彩增強（`train_config.json`）。
- 出發後（實機 state）sim 畫面讓動作偏，但不凍結（動作量比 ≈ 1）；影響集中在 HOME 的出發決定。

數字：`outputs/s10_image_gap/E_all.json`、`home_chunks.json`。

## 4. 未完成／待決

1. 閉環內直接驗證：前視塗黑（訓練見過的 fldrop 輸入）跑 11 集；或前視用實機背景。待 EricC430 決定。
2. HOME 不穩（結論 5）的原因。
3. ep16 sim 杯子起始高度 9.4 mm（不是 0），可能壓到其他物體，杯位待查。
4. 混 DR 資料的模型（目前只有寶特瓶 r164sim*）的閉環：另一個 session 在跑寶特瓶批次。
