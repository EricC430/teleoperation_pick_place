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

### 3-1. 對照組：實機畫面輕微擾動時，HOME 會不會出發（EricC430 追問「是渲染擬真與現實的分布不同，還是別的問題」）

同 §3 的 HOME 幀、實機 state，第 29 步 lift > −60 算出發（`outputs/s10_image_gap/home_chunks_controls.py`）：

| 畫面 | HOME 出發集數 |
|---|---|
| 實機原圖 | 6/11 |
| 實機晚一幀 | 6/11 |
| 實機調暗 15%、對比 +15% | 7/11 |
| **實機模糊 σ 1.5 px** | **0/11** |
| sim（E） | 0/11 |

細節量（灰階 Laplacian 變異數中位，第 0、10 幀，`outputs/s10_image_gap/sharpness.py`）：前視 實機 70、實機模糊 3.5、sim E 38、舊戶外 DR（render_T）134；手腕 7.0／1.7／7.9／18.0。

**解讀**：
- 「不動」排除了資料流（最大差 0）、state 換算（實機畫面＋sim state 與實機相同）、幾何（sim 畫面照實機姿態渲染，殘差 4–5 px，比晚一幀的位移還小，晚一幀照樣出發）。`已查證`（離線）
- 剩下兩個因素疊加：
  - 渲染與實機的畫面分布不同：sim 前視 100% 落在分布外。
  - 這個只用實機資料、沒有色彩或模糊增強訓練的模型，在 HOME 的出發決定很脆弱：實機畫面輕微模糊就 0/11。
  - 推論：出發依賴實機特有的細節紋理；sim 細節量約實機一半，但舊戶外 DR 細節更多也照樣分布外，所以不只是細節多寡，而是細節長相。
- 附帶的實機風險：失焦或手震時，實機也可能卡在 HOME。`未確認`

### 3-2. 渲染器設定是不是瓶頸（Isaac Sim 6.2.0-rc.14，`isaac-lab` 容器）

更正：這份紀錄與先前說的「Isaac Sim 5.1」有誤，容器內 `/isaac-sim/VERSION` 是 6.2.0-rc.14（容器 11/16 重建）；資產網址的 `Isaac/5.1/` 只是資產庫路徑。

**現行設定**（容器內實測）：RTX Real-Time 2.0（`/rtx/rendermode` = `RealTimePathTracing`）、`/rtx/post/aa/op` 3 = DLSS（低解析度輸入、AI 放大）、`/rtx/post/dlss/execMode` 0 = Performance（`dr_render.py` 自己設的）、`/rtx/rtpt/cached/enabled` True、無動態模糊、景深、雜訊。官方文件：6.2 另有 RTX Interactive（Path Tracing），文件說它適合「最終擷取、畫質比對」；Real-Time 2.0 是它的近似（[rendering modes 6.2.0](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/reference_material/rendering_modes.html)、[RT 2.0](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html)、[PT](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_pt.html)）。

**實測**：ep00 HOME 前 11 幀，E 場景三種畫質：

| 畫質 | 與現行逐像素差（灰階平均） | 前視細節量 | sim 時 HOME lift@+29 最大值 |
|---|---|---|---|
| 現行（RT 2.0 + DLSS Performance） | — | 40.5 | −66.8（不出發） |
| RT 2.0 + DLAA（原生解析度） | 0.5 | 40.3 | −66.7 |
| Path Tracing（cache 關；log 顯示 totalSpp 64，設的 256 是否生效 `未確認`） | 2.4 | 41.2 | −67.3 |

實機原圖同幀 −37.9（出發）。**結論**：換到 6.2 最高畫質的渲染模式，畫面只差幾個灰階、模型決定不變；瓶頸不是渲染器設定，而是場景內容與外觀（沒有牆、窗簾、金屬架、泡棉；桌面素色無木紋；手臂沒有電路板與線材；杯子沒有印花）以及實機相機的成像特性（雜訊、壓縮、銳化）。`已查證`（ep00，1 集）

### 3-3. 擺對房間 vs 表面外觀：前視畫面逐區交換（2026-12-01）

EricC430：「先把模擬的桌面位置角度、兩面牆、窗簾位置做一致，以排除物件排列組合還是渲染畫質的差異。」

**房間幾何**：
- 背牆：`scripts/s10_measure_room.py` 用 36 集前視第 0 幀的中位數背景自動偵測桌緣（190 點，殘差 2.4 mm），反投影得到背牆在 pan 軸前方 0.536 m。
- 牆角、桌子右緣、窗簾：EricC430 在網頁工具上手畫（`outputs/s10_room/user_lines.json`），再由 `scripts/s10_room_from_lines.py` 反投影：
  - 桌子是長方形，右後角在 (0.50, −0.80)；
  - 房間牆角在 (0.50, −0.92)，位於桌子右緣再往右約 12 cm；
  - 窗簾貼背牆，下緣離桌面 0.234 m，右端距牆角 2–7 cm。
- 精度約 3 cm：牆角上下兩點投影後差 29 mm；背牆和桌面交界的灰條（推論是線槽）造成最遠端約 6 cm 的不確定。
- 推估值（未量測）：窗簾離牆距離、上緣高度、褶寬；地板高度（`table_top_z` 0.75 是 placeholder）。
- 加進 `dr_render.py` 成為 override `room`；場景檔 `sim/dr_scene_s10_real_like_room.json`。疊圖：`outputs/s10_room/room_render_check.jpg`。

**HOME 出發集數**（11 集；前視為實機畫面，只把指定區域換成 sim；手腕用實機；遮罩外擴 6 px；第 29 步 lift > −60 算出發）：

| 前視中換成 sim 的區域 | 沒有房間（E） | 有房間 |
|---|---|---|
| 無（實機原圖） | 6 | 6 |
| 整張 | 0 | 0 |
| 只有手臂 | 6 | 6 |
| 只有杯子 | 3 | 2 |
| 只有背景（手臂、杯子保留實機） | 0 | 1 |
| 背景中只有牆面＋窗簾 | — | **6** |
| 背景中只有桌面（含右下底座區） | — | **1** |
| 桌面，不含右下底座區（x>600、y>250） | — | **1** |
| 只有右下底座區 | — | 5 |

ep00 同幀特徵距離（前視，實機 p95 0.060）：沒有房間 0.238 → 有房間 0.167；sim 背景造成的動作差 3.50 → 1.99。

**結論**：
- 擺對牆面和窗簾後，這一區已和實機無差別（6/11）。
- 卡住出發的是**桌面表面**：sim 是素色，實機有木紋，也有手臂和底座的陰影差異。其次是杯子外觀。
- 渲染畫質（§3-2）和手臂外觀沒有影響。
- 與 §3-1「實機模糊就不出發」一致（推論：模糊抹掉的正是木紋）。
- 腳本：`outputs/s10_image_gap/home_fg_split.py`、`home_table_split.py`。

### 3-4. 桌面木紋貼圖（2026-12-01）

EricC430：「選擇影像左方沒有被手臂陰影的部分，做桌面木紋貼圖。」

**貼圖做法**（`scripts/s10_table_texture.py`）：
- 在桌面座標裡找最大的正方形，條件是投影後落在 x < 440、桌子後緣下方至少 12 px，結果是 22 cm 見方，畫面 x 120–436、y 272–474。
- 校正成俯視圖，0.43 mm/texel；去掉大範圍亮度；鏡射 2×2，每 44 cm 重複一次。
- `dr_render.py` 的地面新增 `texture` 和 `tile_m`。場景檔 `sim/dr_scene_s10_real_like_room_wood.json`；比對圖 `outputs/s10_room/wood_render_check.jpg`。
- sim 木紋比實機淡、偏粉：貼圖已經帶有實機光線，又被 sim 燈光和自動曝光處理過一次。

**HOME 出發集數**（11 集；只把桌面換掉，不含右下底座區；方法同 §3-3）：

| 桌面來源 | 出發 |
|---|---|
| 實機原圖（同一幀） | 6 |
| 實機中位數背景（靜態桌面，沒有杯子和它的陰影） | 4 |
| sim 木紋 | 2 |
| sim 木紋，每個顏色通道的平均和分散調成和同幀實機一樣 | 2 |
| sim 素色 | 1 |

**解讀**：
- 木紋有小幅幫助（1 → 2）；調色沒有幫助，所以不是整體顏色或亮度的問題。
- 連換成同一房間的靜態真實桌面都少 2 集。可見這個模型在 HOME 的出發決定，依賴當下那一幀桌面的細節，例如杯子陰影、當集光線、感光雜訊。`已查證`（離線，11 集）
- 推論：要讓這個只用實機資料訓練的模型在 sim 裡出發，畫面幾乎要和實機逐幀一樣。再往這個方向追擬真度，回報很低。

## 4. 未完成／待決

1. 閉環內直接驗證：前視塗黑（訓練見過的 fldrop 輸入）跑 11 集；或前視用實機背景。待 EricC430 決定。
2. HOME 不穩（結論 5）的原因。
3. ep16 sim 杯子起始高度 9.4 mm（不是 0），可能壓到其他物體，杯位待查。
4. 混 DR 資料的模型（目前只有寶特瓶 r164sim*）的閉環：另一個 session 在跑寶特瓶批次。
