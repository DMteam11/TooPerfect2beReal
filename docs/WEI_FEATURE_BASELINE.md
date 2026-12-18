# 只看五官比例與皮膚，能分出生成臉嗎？（Facial Feature Baseline）

> **實驗定位**：本文件記錄 WEI 的探索性補充實驗（Facial Feature Baseline），沿用 DA 的臉部特徵測量方式（`face_features_v1`、`roi_v1`）訓練純特徵分類器，檢驗五官幾何與皮膚數值本身能否區分真圖與生成圖。本實驗為已看過 Test 統計分析後新增的探索性對照，不做人物身分辨識，也未整合至團隊正式模型介面（`ExplainableFaceDetector`）。

## 主要發現

**這批影像沒有共同的「假臉更完美」規律。** 五官比例確實能提供線索，但生成方式會改變線索的方向。以下用同一個 Logistic Regression 比較三組，避免每組挑最高分。

- **StyleGAN 的五官較接近平均，單靠這些特徵仍難分真假。** 只看正臉時，比例距離的 Cliff’s δ 為 −0.203。合併九項特徵的 ROC-AUC 只有 0.546，同批 SyntheticSight 達 1.000。群體差異可以存在，兩群個體的分布仍可能大幅重疊。
- **Text-to-Image 的幾何差異和頭部姿勢有關。** 限定正臉後，幾何模型從 0.600 降到 0.499。皮膚模型仍有 0.714，但羽姿發現放大倍率與 Laplacian variance 相關（Spearman ρ 約 −0.51 至 −0.71）。目前無法區分皮膚本身和影像處理的貢獻。
- **Inpainting 的五官更偏離平均。** 正臉的比例距離 δ 為 +0.599，幾何模型達 0.714。218 對雙方皆為正臉的樣本中，合併模型將重繪圖排在原圖之上的比例為 77.1%。有 50 張重繪圖未納入分類，結果只適用於成功測量的影像。
- **與 XAI 一起解讀時，先區分兩個問題。** 這項實驗檢查量化的臉部特徵能否分辨真假。原本的熱圖呈現既有模型在特定影像上的歸因位置。兩者都無法單獨證明既有模型依賴哪個五官、紋理或背景。
- **換用 XGBoost 的整體結論大致相同。** 合併九項特徵的 `Combined_XGB` 在 StyleGAN、Text-to-Image、Inpainting 的 ROC-AUC 分別為 0.618（正臉 0.585）、0.682（正臉 0.617）、0.678（正臉 0.678）；StyleGAN 略高於 Logistic Regression，其餘兩組與同組配對排序率則略低或相近，完整數值見下表。

本次 Test 有 2,248 張共同有效影像。羽姿的特徵表比本次少一張有效 Inpainting。54 項效果量的核對結果見下表與 [yuzi_check.csv](validation/feature_baseline/yuzi_check.csv)。同一批 wiki 真人用於兩組比較，各欄樣本數不宜直接加總。

## Test 上的 ROC-AUC

每欄都比較相對應的真人與假圖。數字越高，假圖越常排在真人之前（排序能力，非正確率）。0.5 表示排序接近隨機。方括號是以身分群組重抽 1,000 次的 95% 區間，只涵蓋評估樣本的變動。既有三模型也重新限定在相同的 2,248 張有效圖上計算，因此數值可能與團隊 2,302 張總表略有差異。完整數值見 [metrics.csv](validation/feature_baseline/metrics.csv)。

| 模型 | ffhq vs stylegan (492 真 / 311 假) | wiki vs text2img (497 真 / 499 假) | wiki vs inpainting (497 真 / 449 假) |
| --- | --- | --- | --- |
| Skin_LR | 0.459 [0.42, 0.50] | 0.719 [0.69, 0.75] | 0.616 [0.59, 0.64] |
| Geometry_LR | 0.586 [0.55, 0.62] | 0.600 [0.57, 0.63] | 0.682 [0.65, 0.71] |
| Combined_LR | 0.570 [0.53, 0.61] | 0.706 [0.68, 0.74] | 0.676 [0.65, 0.70] |
| Skin_XGB | 0.490 [0.45, 0.53] | 0.623 [0.59, 0.66] | 0.580 [0.55, 0.61] |
| Geometry_XGB | 0.639 [0.60, 0.68] | 0.592 [0.56, 0.63] | 0.689 [0.66, 0.72] |
| Combined_XGB | 0.618 [0.58, 0.66] | 0.682 [0.65, 0.71] | 0.678 [0.65, 0.71] |
| Pose_LR | 0.563 [0.52, 0.60] | 0.693 [0.66, 0.72] | 0.552 [0.54, 0.57] |
| Pose_XGB | 0.537 [0.50, 0.58] | 0.634 [0.60, 0.67] | 0.541 [0.51, 0.57] |
| syntheticsight | 1.000 [1.00, 1.00] | 0.476 [0.44, 0.51] | 0.552 [0.52, 0.58] |
| cnndetection | 0.923 [0.90, 0.94] | 0.521 [0.48, 0.56] | 0.673 [0.65, 0.70] |
| univfd | 0.903 [0.88, 0.92] | 0.799 [0.77, 0.83] | 0.888 [0.87, 0.91] |

## 限定正臉後

沿用羽姿的 `pose_ok_15`。鼻尖相對左右下顎的位置偏離中心不超過 0.15，雙眼連線的傾斜角在 ±15° 內。這個子集仍可能有解析度、表情與來源差異。

| 模型 | ffhq vs stylegan (321 真 / 243 假) | wiki vs text2img (263 真 / 413 假) | wiki vs inpainting (263 真 / 270 假) |
| --- | --- | --- | --- |
| Skin_LR | 0.466 [0.42, 0.51] | 0.714 [0.68, 0.75] | 0.627 [0.60, 0.66] |
| Geometry_LR | 0.560 [0.51, 0.61] | 0.499 [0.45, 0.54] | 0.714 [0.67, 0.75] |
| Combined_LR | 0.546 [0.50, 0.59] | 0.637 [0.59, 0.68] | 0.698 [0.66, 0.73] |
| Skin_XGB | 0.476 [0.43, 0.53] | 0.618 [0.57, 0.66] | 0.583 [0.54, 0.63] |
| Geometry_XGB | 0.609 [0.56, 0.65] | 0.517 [0.47, 0.56] | 0.712 [0.66, 0.75] |
| Combined_XGB | 0.585 [0.54, 0.63] | 0.617 [0.57, 0.66] | 0.678 [0.63, 0.72] |
| Pose_LR | 0.494 [0.45, 0.54] | 0.569 [0.53, 0.61] | 0.535 [0.50, 0.57] |
| Pose_XGB | 0.515 [0.47, 0.56] | 0.544 [0.50, 0.59] | 0.500 [0.45, 0.54] |
| syntheticsight | 1.000 [1.00, 1.00] | 0.504 [0.46, 0.55] | 0.566 [0.52, 0.61] |
| cnndetection | 0.924 [0.90, 0.94] | 0.566 [0.52, 0.61] | 0.694 [0.66, 0.73] |
| univfd | 0.912 [0.89, 0.93] | 0.794 [0.76, 0.82] | 0.879 [0.85, 0.90] |

## 跟羽姿的單項分析核對

每格依序列出羽姿和本次重算的 Cliff’s δ。負數表示假圖的測量值傾向比較低。比例距離越低，表示五官越接近 Pilot 真人的平均比例。形狀誤差越低，表示越對稱。

| 指標 | 範圍 | ffhq vs stylegan | wiki vs text2img | wiki vs inpainting |
| --- | --- | --- | --- | --- |
| proportion_typicality | all | -0.212 / -0.218 | -0.078 / -0.071 | +0.502 / +0.509 |
| proportion_typicality | frontal | -0.198 / -0.203 | +0.034 / +0.037 | +0.601 / +0.599 |
| shape_symmetry | all | -0.170 / -0.168 | -0.356 / -0.355 | -0.032 / -0.031 |
| shape_symmetry | frontal | -0.063 / -0.060 | -0.070 / -0.067 | +0.098 / +0.099 |
| skin_smoothness | all | -0.140 / -0.139 | +0.159 / +0.158 | -0.018 / -0.020 |
| skin_smoothness | frontal | -0.096 / -0.094 | +0.110 / +0.109 | -0.024 / -0.024 |
| skin_tone_uniformity | all | -0.128 / -0.127 | +0.510 / +0.511 | +0.212 / +0.215 |
| skin_tone_uniformity | frontal | -0.107 / -0.105 | +0.492 / +0.494 | +0.244 / +0.246 |

完整 54 項比較中，兩邊效果量差異的最大絕對值為 0.0069（完整表見 [yuzi_check.csv](validation/feature_baseline/yuzi_check.csv)）。此處依各特徵有效樣本計算，分類器則使用共同有效樣本。

## 同組配對核對

同一個 `pair_id` 內，假圖分數高於 wiki 真人的比例，平手計半分。這是配對排序率，與上面的 ROC-AUC 計算方式不同（完整 11 模型表見 [pairs.csv](validation/feature_baseline/pairs.csv)）。

| 假圖 | 子集 | 有效對數 | 模型 | 配對排序率 |
| --- | --- | --- | --- | --- |
| text2img | all | 497 | Combined_LR | 72.2% |
| text2img | all | 497 | Combined_XGB | 66.8% |
| text2img | frontal | 221 | Combined_LR | 69.2% |
| text2img | frontal | 221 | Combined_XGB | 61.1% |
| inpainting | all | 448 | Combined_LR | 73.7% |
| inpainting | all | 448 | Combined_XGB | 68.3% |
| inpainting | frontal | 218 | Combined_LR | 77.1% |
| inpainting | frontal | 218 | Combined_XGB | 68.8% |

## Pilot 五折驗證

每張圖都使用沒有看過該群組的模型打分，再合併各折的預測。

| 模型 | ffhq vs stylegan (100 真 / 200 假) | wiki vs text2img (100 真 / 99 假) | wiki vs inpainting (100 真 / 89 假) |
| --- | --- | --- | --- |
| Skin_LR | 0.515 | 0.719 | 0.616 |
| Geometry_LR | 0.524 | 0.610 | 0.713 |
| Combined_LR | 0.553 | 0.729 | 0.718 |
| Skin_XGB | 0.506 | 0.634 | 0.564 |
| Geometry_XGB | 0.647 | 0.581 | 0.653 |
| Combined_XGB | 0.645 | 0.665 | 0.655 |
| Pose_LR | 0.507 | 0.677 | 0.524 |
| Pose_XGB | 0.576 | 0.461 | 0.455 |

## 樣本與方法

| 來源 | Pilot 有效 / 全部 | Test 有效 / 全部 |
| --- | --- | --- |
| ffhq | 100 / 100 | 492 / 493 |
| stylegan | 200 / 200 | 311 / 312 |
| wiki | 100 / 100 | 497 / 499 |
| text2img | 99 / 100 | 499 / 499 |
| inpainting | 89 / 100 | 449 / 499 |
| 總計 | 588 / 600 | 2248 / 2302 |

- **Skin**：使用臉頰與可見額頭的綜合強度變化（Laplacian variance 取自然對數 `ln(max(skin_smoothness, 1e-12))`）與 Lab 色彩變異（`skin_tone_uniformity`）。兩者會受縮放、光線和壓縮影響。
- **Geometry**：使用眼距、臉高、鼻寬、嘴寬相對下顎寬度的比例，眼到嘴距離相對臉高的比例、`shape_symmetry` 左右對稱誤差，以及五官比例到訓練真人分布的 Mahalanobis distance（`proportion_typicality`）。
- **Combined**：合併以上九個數值（順序：5 項比例、`shape_symmetry`、`proportion_typicality`、`ln(max(skin_smoothness, 1e-12))`、`skin_tone_uniformity`）。**Pose** 對照只使用水平轉頭（`yaw_dev`）與歪頭幅度（`|roll_deg|`）。分類器沒有輸入原圖、背景、來源或定位失敗標記；前處理的定位與分割仍會接觸原圖。
- **模型設定**：LR 是標準化（`StandardScaler`）後的 Logistic Regression；XGB 是 120 棵深度上限 3 的 XGBoost（`learning_rate=0.05`、`reg_lambda=2`、`min_child_weight=5`、`seed=2026`）。兩者皆做類別加權，每種設定只訓練一個跨來源模型，沒有依 Test 調參。
- **驗證與對照**：以群組做 5 折 `StratifiedGroupKFold`（依 `subset` 分層），每折重估真人比例參考和標準化參數。最終以有效 Pilot 重訓，既有三模型用相同有效 Test 的 `score_fake` 比較。既有模型訓練資料不同，無法把差距直接歸因於特徵，也不能用來推算臉部特徵的貢獻百分比。

| 跨切分檢查 | Pilot 唯一值 | Test 唯一值 | 交集 |
| --- | --- | --- | --- |
| sample_id | 600 | 2302 | 0 |
| path_orig | 600 | 2302 | 0 |
| identity_key | 400 | 1304 | 0 |
| pair_id | 100 | 499 | 0 |
| digest | 600 | 2302 | 0 |
| phash | 585 | 2233 | 0 |

`digest` 是解碼後 RGB 的 SHA-256（完整查核表見 [audit.csv](validation/feature_baseline/audit.csv)）。群組按表內任何非空相同鍵合併，仍可能漏掉未註記的同人或近似圖片。定位失敗會造成選樣偏差，尤其是 Inpainting。

## 來源、產物與重現

- **相關文件與程式**：[羽姿的分析](YUZI_PHASE2.md) · [DA 的特徵程式](../experiments/features/) · [基線重現程式](../experiments/features/baseline.py)
- **Git 內驗證表格**：`docs/validation/feature_baseline/`（`metrics.csv`、`pairs.csv`、`audit.csv`、`yuzi_check.csv`）
- **未納入 Git 的大型產物（已備份至團隊共用 Google Drive `feature_baseline_2026-12-18/`）**：逐圖特徵表 `features.csv`、逐圖分數表 `scores.csv`、最終訓練模型（`*_LR.joblib`、`*_XGB.json`）與真人比例參考 `reference.npz`。
- **重現指令**（從 repo 根目錄執行，需先依 `GUIDELINES.md` 備妥 `data/images/` 與 `weights/selfie_multiclass_256x256.tflite`，並安裝 `scikit-learn`、`xgboost`、`joblib`）：

```bash
python -m experiments.features.baseline landmarks --work-dir results/feature_baseline --device cuda
python -m experiments.features.baseline extract --work-dir results/feature_baseline
python -m experiments.features.baseline fit --work-dir results/feature_baseline
python -m experiments.features.baseline report --work-dir results/feature_baseline
python -m experiments.features.baseline verify --work-dir results/feature_baseline
```

> 註：原始實驗採用 `roi_v1` 及 CUDA 定位，與不同硬體／CPU 執行環境可能略有數值差異。換資料時請在新目錄重建快取。此為已看過 Test 分析後新增的探索實驗，無法證明既有模型使用同樣的特徵。
