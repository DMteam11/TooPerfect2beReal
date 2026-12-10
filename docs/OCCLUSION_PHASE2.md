# 第二階段：遮擋與平滑（HSIANG）

**負責人**：HSIANG
**程式位置**：`experiments/occlusion/`（`run.py`、`perturb.py`、`perturb_v1.json`）、`tools/merge_perturbations.py`
**分支**：`hsiang/occlusion`

## 1. 目前狀態

| 項目 | 狀態 |
|---|---|
| 遮擋與平滑函式、主流程、單元測試 | 完成 |
| 平滑方法與強度 | 採用 DA 的正式設定（`da/tcav` 分支），目前只跑 strong |
| 門檻 | 兩組：`official` 與 `pilot_youden` |
| pilot 600 張（三模型） | 完成，合併後 72,000 列通過檢查 |
| 正式 2,302 張（三模型） | 完成，合併後 276,240 列通過檢查，ROI 失敗 54 張 |
| 結果分析（翻轉率、與隨機對照比較、圖表） | **未完成** |

正式結果的 `perturbations.csv` 與各模型的 `run_info.json` 放在小組共用雲端，`results/` 不進 git。

## 2. 區域定義

| 區域 | 定義 |
|---|---|
| `eyes`、`mouth`、`cheeks` | `roi_v1` 的遮罩 |
| `forehead` | DA 的 `forehead_mask()`，與 `roi_v1` 的 background、皮膚分割取交集；有效像素不足時不產生 |
| `skin`（實驗組） | `cheeks ∩ 可見皮膚` ∪ 可見額頭，與 DA 的實驗相同 |
| `background`（對照組） | `roi_v1` 的 background，扣掉可見皮膚與額頭的幾何範圍，與 DA 的實驗相同 |
| `left_half`、`right_half` | 臉部中以雙眼中點為界的左右兩半 |

遮擋會對以上 8 個區域各做一次，並產生同面積隨機位置的對照（由 `roi.build_controls` 產生，依 `roi_v1` 規則）。`skin` 與 `background` 的對照依規則不產生。

## 3. 擾動方法與參數

**遮擋**（所有 8 個區域）

| 參數 | 值 | 狀態 |
|---|---|---|
| 灰階值 | 127 | 暫定，HSIANG 的預設值 |

**平滑**（只做 `skin` 實驗組與 `background` 對照組）

依 DA 的正式設定，見 `da/tcav` 分支的 `docs/TCAV_EXPERIMENTS.md`。

| 方法 | 參數（strong） |
|---|---|
| `frequency`（頻帶衰減） | Gaussian σ 0.5 與 σ 3.5 的亮度差 |
| `bilateral`（雙邊濾波） | 直徑 17、色彩 σ 0.09、空間 σ 5 |

共同規則：
- 亮度差乘上羽化權重（遮罩內由邊界向內 6 像素線性上升，遮罩外為 0），加回 RGB。
- 背景對照的權重分布與皮膚相同（DA 的 `match_background_alpha`）。
- 皮膚的有效條件：額頭 Laplacian 有效，且羽化後權重大於 0.9 的像素至少 300 個。不符合時，該圖的平滑列留空。

## 4. 門檻

每個擾動各產生兩列：
- `official`：各模型的官方門檻（CNNDetection 為 0.5）。
- `pilot_youden`：用 pilot 資料算出的候選門檻，來源是 `docs/validation/formal_results/pilot_thresholds_youden.json`。DA 與 YUZI 的正式分析也使用這兩組門檻，本實驗兩組都報告。

## 5. 執行方式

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

上面是 pilot 的數字；正式清單用 `--expected-samples 2302 --expected-failed 54`。

檢查項目：列鍵不重複、`delta_score` 與分數一致、三模型的 `sample_id` 集合相同、ROI 失敗圖數符合預期。

## 6. 輸出

| 檔案 | 內容 |
|---|---|
| `perturbations.csv` | 契約第 5 節的欄位，每列為 `(sample_id, model, perturbation_id, threshold_id)` |
| `occlusion_plan.json` | 本次執行的擾動清單與門檻 |
| `run_info.json` | 清單、切分、模型、權重 SHA-256、前處理、裝置、門檻來源、PyTorch 版本 |

`perturbation_id` 格式為 `區域|real或ctl|方法|強度`，例如 `eyes|real|occlude|127`、`skin|real|frequency|strong`、`background|ctl|bilateral|strong`。

每張圖共 20 組擾動（遮擋 16 組 + 平滑 4 組），乘上兩組門檻，每張圖 40 列。

## 7. 測試

```
python -m unittest tests.test_occlusion tests.test_occlusion_run tests.test_merge_perturbations
```

## 8. 尚未完成

- **結果分析**：各模型、各區域的分數變化與翻轉率，並和同面積隨機對照比較。
- **強度對照**：分工表的完成定義包含強度對照，目前只有 strong，是否補跑其他強度待定。
- **數值比對**：平滑是依 DA 的公式重新實作，尚未與他的輸出逐張比對。
- **目視抽查**：只看過少量 pilot 樣本（`tools/visualize_occlusion.py`），遮罩與改動位置正確；側臉的臉頰遮罩可能蓋到眼鏡等非皮膚處。
