# 2026-12-10 ASPIRE 接 OMX（模擬器）：接口、SAM3、Contact-GraspNet、第一次整條流程

**性質：** 分析／開發（只有模擬，沒有動實機）。參與：霆翰＋Claude。
**程式：** `aspire_omx/`、`scripts/aspire_omx_*`；ASPIRE 本體 `~/ASPIRE` @ `fa00f0e`，沒改。
**run 目錄：** `~/isaaclab_volume/aspire_omx_runs/<時間戳>/`（physics log、render）。下面的數字取自當時的終端輸出，沒有另存結果檔。

## 一、結論

- 模擬器接得上 ASPIRE 的 `CapApi`（觀測、移動、夾爪、回原點）；SAM3 找得到瓶子。
- **固定腳本的整條流程沒有成功過一次**。最遠到「夾住並舉起 8.2 cm」，卡在桶上方的放置姿態 IK 無解。
- 主要瓶頸是抓取：Contact-GraspNet 的候選多半不在 5 軸手臂做得到的姿態。

## 二、接口

| 檢查 | 結果 |
|---|---|
| `aspire_omx_smoke.py` | 全過（雙相機 RGB-D、軌跡執行、過期軌跡拒絕、夾爪、超限 clamp、physics log） |
| `aspire_omx_api_live.py` | 全過：`move_to_pose` 誤差 5.7 mm、不可達姿態回 `ik_unreachable`、`go_home` 誤差 0.5 mm |

伺服模型有固定偏差（lift 約 2°、flex 約 2.7°），開迴路會差 10–20 mm，所以 adapter 加了 `offset_correction`（類似積分項，預設開）。

## 三、SAM3

`scripts/aspire_omx_sam3_service.sh`（:8114，`lerobot-gpu` image，權重 3.3 GB）。front-left、4 個擺位，對照用模擬器真值做的遮罩，IoU 0.80–0.88。看過 seed 1 疊圖：參考遮罩漏掉瓶肩瓶口，SAM3 有包到。
沒測：手腕相機、干擾物、真機影像、透明瓶身的深度。

## 四、Contact-GraspNet 可達性

`scripts/aspire_omx_grasp_reach.py`，8 個擺位，用模擬器真值切瓶子點雲。

- 156 個候選，只有 14 個（9%）在「位置正確且姿態誤差 ≤ 10°」內，≤ 1° 的 1 個；8 個擺位中 3 個有至少一個。
- 多數候選從相機側接近（偏出徑向垂直面的中位數 44°），不少朝上。
- 原因：5 軸手臂的工具軸只能落在「通過底座旋轉軸與目標點的垂直面」內。

## 五、座標對應與合成抓取

CGN 候選 → `end_effector_link` 的對應在 `aspire_omx/grasp.py`。繞過 CGN、在瓶軸上造置中抓取（只測 seed 5 一個擺位）：

| 俯角 | 結果 |
|---|---|
| 10° | 夾住並舉起（瓶子升 8.2 cm，合爪讀數停在 0.32；空爪 0.04–0.06） |
| 30° | 只升 1.9 cm（原因沒查） |
| 50° | 接近時把瓶子推走 106 mm |

接近段要走笛卡兒直線；關節空間直線把瓶子推走 60 mm。
未確認：`end_effector_link` 原點比指墊中段前面約 16–19 mm，CGN 的接觸線對應哪一個沒判定（`pad_depth_m` 參數）。

## 六、整條流程（`scripts/aspire_omx_pipeline.py`）

SAM3 → 點雲 → CGN → 5 軸 IK 篩選 → 直線接近 → 閉爪 → 舉 8 cm → 搬到桶上方 → 放開。固定腳本，沒有 LLM、沒有碰撞檢查。

**第一次，8 個擺位：0/8。** 其中「夾住」的判定寫錯（多要求合爪讀數 > 0.15，但夾瓶頸會合到 0.12），所以這次的「沒夾住」不可信。可用候選數（姿態誤差 ≤ 1／10／20／30°）：

| seed | 候選 | ≤1° | ≤10° | ≤20° | ≤30° |
|---|---|---|---|---|---|
| 1 | 100 | 0 | 0 | 0 | 0 |
| 7 | 100 | 1 | 4 | 18 | 29 |

另外 seed 2、3 在 30° 內也是 0 個；seed 0、4、5、6 有可試的候選但沒夾住。

**判定改成只看瓶子升 ≥ 4 cm 後重跑 3 個**（候選每次重新取樣，數字與上次不同，單次、不是成功率）：

| seed | 結果 |
|---|---|
| 0 | 30° 內 1 個候選；夾住、舉起 8.2 cm（閉爪前瓶軸偏 0.2／−0.4／0.3 cm）；**桶上方姿態 IK 無解**（原因沒查） |
| 7 | 閉爪前偏差 1 cm 內，但夾空（讀數 0.07，原因沒查） |
| 4 | 30° 內沒有候選 |

## 七、已知問題（寫這份時）

- `OmxAdapter.check_success()` 回 `(bool, dict)`，ASPIRE 的 `run.py` 做 `bool(task_success)`，非空 tuple 恆真 → 接上 `cap-harness run` 會每集都記成功。
- 成功判定門檻（`success.py`）是暫定的，沒檢查夾爪有沒有放開。
- 沒有接進 `cap-harness run`、沒有 LLM 迭代迴圈、沒有真機 adapter。
- 夾爪開合範圍、部分關節限位未量（程式內標 [未確認]）。

## 下一步

1. 受限抓取後端（只產生徑向、低俯角候選）＋查桶上方 IK 無解，固定腳本成功一次後跑 20 個擺位拿基準。
2. 修 `check_success`，接進 `cap-harness run`。
3. 之後才開 LLM 迭代迴圈。
