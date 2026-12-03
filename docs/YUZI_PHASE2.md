# YUZI 第二階段：效能與統計

依 Team Plan v6.0 第 4 頁與 [INTERFACE_CONTRACT.md](../INTERFACE_CONTRACT.md) §5。

| 工作項目 | 程式 | 輸入 | 狀態 |
|---|---|---|---|
| 三模型辨識表現、95% CI | `experiments/performance/metrics.py` | DA 的正式 `predictions.csv`（官方與 pilot Youden 門檻） | 可執行 |
| FP/FN 清單（交 WEI） | 同上，輸出 `error_cases.csv` | 同上 | 可執行 |
| 頭部姿勢檢查（對稱度的干擾因素） | `experiments/features/pose.py` | 正式 test 影像、HSIANG 的 ROI 工具 | 可執行（CPU 約 30 分鐘） |
| 臉部特徵組間差異、特徵與分數相關 | `experiments/features/stats.py` | DA 的 `features.csv`（face_features_v1），可加 `--pose` | 等 DA 交付特徵表 |

## 1. 效能指標

```powershell
python -m experiments.performance.metrics                  # 2000 次 bootstrap，CPU 約 4 分鐘
python -m experiments.performance.metrics --bootstrap 200  # 快速試跑
```

輸出在 `results/performance/`：

| 檔案 | 內容 |
|---|---|
| `metrics_summary.md` | 報告用的主要表格 |
| `metrics_long.csv` | 模型 × 門檻 × 組別 × 指標，每列一個估計值和 95% CI |
| `auc_differences.csv` | 兩兩模型的 AUC 差（配對 bootstrap） |
| `error_cases.csv` | FP/FN 清單，給 WEI 用 |
| `run_info.json` | 輸入檔的 SHA-256、seed、bootstrap 次數 |

**分組**：每組都同時有真圖和假圖。

| 組別 | 真圖 | 假圖 |
|---|---|---|
| `GAN` | FFHQ | StyleGAN |
| `DFF_text2img` | wiki | text2img |
| `DFF_inpainting` | wiki | inpainting |
| `DFF_all` | wiki | text2img + inpainting（與 DA 的 comparison 表一致） |
| `overall` | 全部 | 全部 |

`*_wiki420` 是壓縮格式的敏感度檢查：wiki 只保留原圖 chroma subsampling 為 4:2:0 的照片，和 SD 原圖相同。

**指標**：
- 與門檻無關：ROC-AUC、Average Precision。
- 與門檻有關：Accuracy、Balanced accuracy、Precision、Recall、Specificity、F1、FPR、FNR，以及 TP/FP/TN/FN。
- 門檻有兩組：`official`（各模型官方值）與 `pilot_youden`（用 pilot 選出，正式 test 沒有參與）。

**模型間 AUC 差**：p 值來自 2000 次配對 bootstrap，解析度是 1/2000。沒有任何一次方向相反時記為「< 0.001」，不寫成 0。5 個主要組別 × 3 組模型配對共 15 個比較，另外做 Holm 校正。

**信賴區間**：95% percentile bootstrap，以 `identity_key` 為抽樣單位，所以同一張 DFF 照片的三個版本會一起被抽到。140k 的真、假兩類分層抽樣。三個模型共用同一組 bootstrap 樣本，所以模型之間的 AUC 差是配對比較。

**`error_cases.csv`**：契約規定的欄位，另外加上 `subset`、`comparison`、`generator`、`margin`（分數與門檻的距離）。每個模型 × 門檻內，依錯誤類型和 `margin` 由大到小排序，最有信心的錯誤排在最前面。

## 2. 頭部姿勢檢查

Phase 1 用 140k 預跑時，StyleGAN 的正臉比例比 FFHQ 高（eval 組 79.0% vs 64.7%，z ≈ 3.9；explore 組 74.0% vs 68.5%，不顯著）。但那批圖不是現在的正式清單，所以要在正式 test 上重新確認。

```powershell
python -m experiments.features.pose --limit 20   # 每個 subset 先試 20 張
python -m experiments.features.pose              # 正式 test 2500 張
```

- 使用 HSIANG 的 `roi_v1` 偵測 68 點，定位成功／失敗與特徵表一致。
- `yaw_dev` = |鼻尖到左右下顎距離比 − 0.5|，越大頭轉越多；`roll_deg` 是兩眼連線的傾斜角度。
- 正臉的定義在 yaw 門檻 0.10、0.15、0.20 三種設定下都計算，確認結論不受門檻影響。
- 同來源 real vs fake：`yaw_dev`、|roll| 做 Mann-Whitney U 和 Cliff's δ；正臉比例做 Fisher exact。
- 輸出在 `results/pose_test/`（`pose.csv`、`pose_summary.md`）。之後跑特徵統計時加上 `--pose results/pose_test/pose.csv`。

## 3. 特徵統計

DA 交付 `features.csv` 後執行：

```powershell
python -m experiments.features.stats --features results/features_test_v1/features.csv --pose results/pose_test/pose.csv
```

| 分析 | 方法 |
|---|---|
| ROI 失敗 | 各 subset 的 `roi_failed` 比例；同來源 real vs fake 用 Fisher exact 檢定 |
| 三組比較（依原計畫） | 真人／GAN／Diffusion 三組做 Kruskal-Wallis，事後比較用 Dunn + Holm，效果量用 Cliff's δ；另外做五個 subset 的版本 |
| 同來源比較（主要結論） | FFHQ vs StyleGAN、wiki vs text2img、wiki vs inpainting：Mann-Whitney U、Cliff's δ [95% CI]；wiki vs inpainting 另依 `pair_id` 做配對 Wilcoxon |
| 干擾因素 | 特徵與 `upscale`（DFF 裁切的放大倍率）、wiki 原圖 JPEG 品質的 Spearman 相關；有 `--pose` 時加上特徵與 `yaw_dev`、\|roll\| 的相關 |
| 只看正臉 | 有 `--pose` 時，同來源比較再只用 `pose_ok_15` 的圖做一次；效果量明顯變小代表原本的差異有一部分來自頭部姿勢 |
| 分數相關 | 三個模型的 `score_fake` 與各特徵在每個 subset 內做 Spearman 相關，再做 Holm 校正 |
| 圖 | 每個特徵一張五組 violin plot |

兩個真人來源（FFHQ、wiki）本身差異很大，所以「真 vs 假」的結論以同來源比較為主。分數相關在 subset 內計算，因為該 subset 的真假標籤固定，避免把真假差異誤當成「特徵與分數相關」。

## 4. 目前的結果

正式 test，2000 次 bootstrap。

| 模型 | GAN | DFF_text2img | DFF_inpainting |
|---|---|---|---|
| CNNDetection | 0.913 [0.896, 0.929] | 0.519 [0.483, 0.555] | 0.681 [0.659, 0.703] |
| SyntheticSight | 1.000 [1.000, 1.000] | 0.476 [0.441, 0.512] | 0.557 [0.529, 0.584] |
| UnivFD | 0.903 [0.884, 0.920] | 0.798 [0.772, 0.824] | 0.894 [0.876, 0.912] |

1. **SyntheticSight**：在自己的訓練分布（FFHQ vs StyleGAN）上完美，但在 text2img 上接近隨機（AUC 0.476，CI 涵蓋 0.5）。
2. **UnivFD**：唯一能泛化到 Diffusion 的模型。在三個 DFF 組別上都顯著優於另外兩個模型，配對 bootstrap 的 AUC 差 CI 都不含 0，Holm 校正後 p < 0.001。
   - DFF_text2img 上 CNNDetection 比 SyntheticSight 高 0.043 [0.004, 0.082]，未校正 p = 0.031，Holm 校正後 p = 0.062，不視為顯著。
3. **inpainting 比 text2img 容易偵測**：三個模型都一樣。inpainting 的臉部常有明顯變形，而且是貼回原照片的。
4. **門檻**：官方門檻下，CNNDetection 幾乎全判為真（正式 test 只抓到 19 張假圖）；UnivFD 的 recall 也只有 0.35。改用 pilot Youden 門檻後，整體 balanced accuracy：CNNDetection 0.506 → 0.666、UnivFD 0.670 → 0.771；SyntheticSight 只從 0.675 到 0.691。結論是 AUC 可以排序，但分數沒有校準。
5. **壓縮格式**：wiki 只留 4:2:0 時，UnivFD 的結果幾乎不變；CNNDetection 在 DFF 上略降（inpainting 0.681 → 0.646），但兩個 CI 有重疊。目前沒有證據顯示 chroma subsampling 是主要線索。

**ROI 失敗率**（HSIANG 的 roi_v1，正式 test）：inpainting 是 51/500（10.2%），其他組都 ≤ 2/500。wiki vs inpainting 的 Fisher p < 0.001。所以 inpainting 的特徵統計是在「臉部定位得到的」子集上做的，被排除的多半是臉部變形最嚴重的圖，報告中要註明這個選擇偏誤。
