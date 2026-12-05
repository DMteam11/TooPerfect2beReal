# 第二階段：遮擋與擾動（HSIANG）

**負責人**：HSIANG
**程式位置**：`experiments/occlusion/`（`run.py`、`perturb.py`、`perturb_v1.json`）、`tools/merge_perturbations.py`
**分支**：`hsiang/occlusion`

## 1. 目前狀態

| 項目 | 狀態 |
|---|---|
| 擾動函式（遮擋、局部模糊）與測試 | 完成 |
| 主流程 `run.py`（區域、對照、分數、CSV） | 完成，smoke 10 張已跑通 |
| pilot 600 張（三模型，兩組門檻） | 重跑中，供負責人自行檢查，見 `results/pilot_occlusion_*` |
| 合併與檢查工具 | 完成 |
| 門檻 | 決定採用兩組：`official` 與 `pilot_youden` |
| 平滑強度 | **暫定**（sigma 2.0、4.0），等 DA 定案 |
| 正式 2,302 張 | **未執行**，等平滑定案 |

## 2. 區域定義（採用 DA 更新後的內容）

| 區域 | 定義 |
|---|---|
| `eyes`、`mouth`、`cheeks` | `roi_v1` 的遮罩 |
| `forehead` | DA 的 `forehead_mask()`，與 `roi_v1` 的 background、皮膚分割取交集；有效像素不足時不產生 |
| `skin` | cheeks ∪ forehead，對應 DA 的皮膚綜合指標；額頭不足時只用 cheeks |
| `background` | `roi_v1` 的 background 扣掉 forehead |
| `left_half`、`right_half` | 臉部中以雙眼中點為界的左右兩半 |

每個區域另有一個同面積的隨機位置對照（由 `roi.build_controls` 產生，沿用 `roi_v1` 的規則）。`skin` 與 `background` 面積大，依 `roi_v1` 規則不產生對照。

## 3. 擾動方法與參數（`perturb_v1.json`）

| 方法 | 參數 | 狀態 |
|---|---|---|
| `occlude`（遮擋） | 灰階值 127 | 暫定，HSIANG 的預設值 |
| `smooth`（高斯模糊） | sigma 2.0、4.0 | **暫定**，待 DA 定案；定案後只重跑平滑的列 |

門檻有兩組，每個擾動各產生兩列：
- `official`：各模型的官方門檻（CNNDetection 為 0.5）。
- `pilot_youden`：用 pilot 資料算出的候選門檻，來源是 `docs/validation/formal_results/pilot_thresholds_youden.json`。DA 與 YUZI 的正式分析也使用這兩組門檻，因此本實驗兩組都報告。

## 4. 執行方式

單一模型（以 pilot 為例）：

```
python run.py --config configs/occlusion.<model>.pilot.local.json
```

設定檔格式見 `configs/occlusion.smoke.local.json`，`experiment` 填 `occlusion`，`split` 填 `pilot` 或 `test`。

三個模型合併並檢查：

```
python -m tools.merge_perturbations \
  --inputs results/<run>/cnndetection results/<run>/syntheticsight results/<run>/univfd \
  --out results/<run>/merged --expected-samples 600 --expected-failed 12
```

檢查項目：列鍵不重複、`delta_score` 與分數一致、三模型的 `sample_id` 集合相同、ROI 失敗圖數符合預期。

## 5. 輸出

| 檔案 | 內容 |
|---|---|
| `perturbations.csv` | 契約第 5 節的欄位，每列為 `(sample_id, model, perturbation_id, threshold_id)` |
| `occlusion_plan.json` | 本次執行的擾動清單與門檻 |
| `run_info.json` | 清單、切分、模型、權重 SHA-256、前處理、裝置、門檻來源、PyTorch 版本 |

`perturbation_id` 格式為 `區域|real或ctl|方法|強度`，例如 `eyes|real|occlude|127`、`cheeks|ctl|smooth|2.0`。

## 6. 測試

```
python -m unittest tests.test_occlusion tests.test_occlusion_run tests.test_merge_perturbations
```

## 7. 尚未完成、需要他人配合

- **DA**：平滑的強度（sigma 或其他參數），以及平滑套用的範圍。
- **正式 2,302 張**：等平滑定案後執行。
- **目視抽查**：挑幾張圖確認遮罩位置正確，之後再交給 WEI。
- **平滑定案後**：刪除暫定值的平滑列，只保留定案的強度。
