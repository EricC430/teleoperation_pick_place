# 紙盒＋寶特瓶合訓 300k：sim 閉環（寶特瓶 36 點、紙盒 36 個未見過擺位） — 2026-12-15

> **性質**：實驗（模擬器內的閉環評估）。
> **參與**：EricC430（要求登記與評估、指示丟掉 ep185、指示接續訓練）、Claude（AI，操作、整理）。
> **模型**：`bottle_real164_sim96_carton_1212_augfl_fldrop_p30_w30` / 300k，hash `6b78a9a14572`（`../models.md`）。訓練資料＝`bottle_real164_sim96_1121`（ep 0–259）＋`sim_oracle_carton_20261212` 162 集（oracle 麥香鋁箔包示範，`scripts/oracle_carton_demos.py`）；`exclude_episodes: [134]` → 421 集、190702 幀，紙盒約 43 % 幀。訓練 12/13 23:15 → 12/15 01:32，最終 loss 0.038。
> **設定**：房間＋木紋場景（`sim/dr_scene_s10_real_like_room_wood_bottle.json`）、標定前視相機、TE −0.01（`n_action_steps=1`）、`phys_hz=480`、SDF 手指碰撞。

## 結論

1. **寶特瓶（v4 清單 36 點）進桶 21/36**：untouched 3、knocked 7、dropped 3、toppled 2。同場景 r164s96 200k（12/02）24/36、v4 7–9/36。21 vs 24 分不出差別（36 集要差約 8 點以上，`2026-12-09_floor1209_scene.md`），只能說加紙盒資料沒有明顯傷到寶特瓶。`已查證`（score 輸出）
2. **紙盒（36 個未見過擺位）進桶 14/36（39 %）**：untouched 19、dropped 2、toppled 1。`已查證`
3. **紙盒的 19 集 untouched 依夾爪動作分三類**（`min` 取自 sim 的 gripper state）：10 集整段 600 幀沒閉爪（讀數一直在起始的 59）、7 集閉爪夾到空氣（50–53）、2 集閉在紙盒寬度（55–56）但沒舉起。**沒閉爪的 10 集是時間不夠還是猶豫，沒查。** `已查證`（分類）／`未確認`（原因）
4. 紙盒成績跟距離、方向看不出規律：r < 25 cm 3/11、25–32 cm 6/12、≥ 32 cm 5/13；方向 0–60° 7/15、60–120° 5/14、120–180° 2/7。每格 7–15 集，差距分不出來。`已查證`
5. **解讀限制**：兩個都是模擬；紙盒訓練資料全是 oracle 模擬示範，沒有實機紙盒；紙盒與寶特瓶不能直接比（物件、示範來源、擺位清單都不同）；**沒有對照組**（沒有「只用寶特瓶資料訓練的模型去抓紙盒」），看不出加紙盒資料有沒有幫到紙盒。

## 紙盒 36 點怎麼來的

- 與紙盒訓練的 train 清單（`campA_136sym_*_train.csv`，70 點，oracle 用了 59 點）**零重疊**：`campA_136sym_*_eval-close.csv` 36 點中 33 點＋`eval-open` 的 `eval-open_001／003／004`，存為 `configs/placements/carton_eval36_20261215.csv`。
- eval-close 有 3 點（r = 36.4、38.8、39.0 cm）oracle 換 6 個方向都規劃不出抓取（`oracle_carton_demos.py` 註解：40 cm 以上抓不到），所以紙盒實際可抓範圍約到 r 36 cm。其餘點若第一個方向規劃不出，最多重抽 6 次方向。
- 紙盒方向每集隨機（新種子 7），質量、摩擦隨機（沿用 oracle 的範圍）。每集固定 600 幀（40 s）。
- ep185 的處理（訓練資料）：recovery 示範開頭夾爪卡在 55.4 沒閉到底（原因 `未確認`，推測是模擬接觸），匯出時丟掉；`recovery_cut` 現在對這類集數回傳 None 並跳過。

## 速度：2 路並行

紙盒 36 集用 2 路各半（ep00–17、ep18–35）跑：牆鐘 22:01:43 → 00:37:51 ＝ **2 小時 36 分**，每幀 0.81 秒。若單路，以測得的每幀 0.745 秒＋每集約 40 s 啟動推算約 4.9 小時（`推論`，沒有真的單路跑）。提升約 1.9 倍。分析見 `2026-12-15_s10_parallel_slowdown_revisited.md`。

## 還沒做

- 沒閉爪的 10 集：看手臂 600 幀內走到哪（時間不夠 vs 停住）。
- 沒有對照組（寶特瓶-only 模型抓紙盒）。
- 沒有實機紙盒資料與實機測試。
- 接續訓練到 400k 已完成（12/16 12:27，hash `878cb566c1b2`）；400k 還沒評估。300k、400k 都已上傳 Hub（private）。

## 追加（12/16–17）：瞄歪是哪一種問題（400k，離線）

背景：實機（400k）紙盒瞄得不準、會停在張爪位置（EricC430 目視，沒有錄影）。離線量「閉爪前某幀的觀測 → 預測的閉爪姿態」對示範的偏差（度，中位數）。

1. **訓練集上幾乎完全照做**：紙盒 162 集，閉爪前 90／60／30／10 幀，各關節 0.2–0.9°，沒有一集 pan > 5° 或 roll > 30°；畫面加 3／1 幀延遲沒有差別。實機寶特瓶 41 集（參考）0.3–1.8°。`已查證`（`scripts/s10_offline_train_pred.py`，`outputs/s10_closed_loop/offline_train_pred_400k.csv`）
2. **換外觀（背景、地面、燈光重抽，軌跡不變）幾乎沒影響**：30 集，原外觀 pan 0.4–0.5° → 新外觀 c-90 1.3°、c-60 0.9°、c-30／c-10 0.6°；roll ≤ 1.1°；沒有超過門檻的集數。事先的假設「靠背景背答案」**不成立**。`已查證`（`scripts/s10_rerender_bg.sh`＋`s10_offline_bg_swap.py`，`offline_bg_swap_400k.csv`）
3. **還沒分開的**（`未確認`）：新擺位／新方向的泛化（36 點沒有示範渲染）；閉環漂離示範軌跡；實機與模擬的外觀差（紙盒印刷是自己畫的、手臂沒有線、沒有實機紙盒資料）。
4. 停住：300k 模擬閉環 11 集沒閉爪中 9 集手臂在第 90–130 幀後不動、爪開約 70。紙盒 oracle 示範閉爪前最長近似靜止段中位數 76 幀（寶特瓶 34 幀）。「示範停頓造成停住」是 `推論`，推論端設定對照（TE、`n_action_steps`）還沒跑。

## 檔案

- 寶特瓶：`outputs/s10_closed_loop/bottle_cl36_room_c1212k300_tem001.csv`；`~/isaaclab_volume/s10_action_track/meas_bottle/cl_epNN/cl_c1212k300room_1_tem001/`。
- 紙盒：`outputs/s10_closed_loop/carton_cl36_room_c1212k300_tem001.csv`；`~/isaaclab_volume/s10_action_track/meas_carton/cl_epNN/cl_c1212k300room_1_tem001/`；擺位資料 `~/isaaclab_volume/dr/oracle_carton_eval36_20261215/`。
- 腳本：`scripts/s10_cl_carton_k300.sh`（寶特瓶）、`scripts/s10_cl_carton_eval.sh`＋`scripts/s10_cl_rerun_carton.sh`（紙盒）、`scripts/s10_closed_loop_score.py --carton`。
