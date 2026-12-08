# YUZI 第二階段：效能與統計

依 Team Plan v6.0 第 4 頁與 [INTERFACE_CONTRACT.md](../INTERFACE_CONTRACT.md) §5。

| 工作項目 | 程式 | 輸入 | 狀態 |
|---|---|---|---|
| 三模型辨識表現、95% CI | `experiments/performance/metrics.py` | DA 的正式 `predictions.csv`（官方與 pilot Youden 門檻） | 可執行 |
| FP/FN 清單（交 WEI） | 同上，輸出 `error_cases.csv` | 同上 | 可執行 |
| 頭部姿勢檢查（對稱度的干擾因素） | `experiments/features/pose.py` | 正式 test 影像、HSIANG 的 ROI 工具 | 可執行（CPU 約 30 分鐘） |
| 臉部特徵組間差異、特徵與分數相關 | `experiments/features/stats.py` | DA 的 `features.csv`（face_features_v1），可加 `--pose` | 已完成，結果見第 5 節 |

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

```powershell
python -m experiments.features.stats --features results/features_test_v1/features.csv --manifest results/test_manifest_2302.csv --pose results/pose_test/pose.csv
```

DA 的 `features.csv` 涵蓋原始 2,500 張；加上 `--manifest` 後只取 2,302 張清單內的圖。輸出在 `results/features_stats/`，已複製到 `docs/validation/features_stats/`。

| 分析 | 方法 |
|---|---|
| ROI 失敗 | 各 subset 的 `roi_failed` 比例；同來源 real vs fake 用 Fisher exact 檢定 |
| 三組比較（依原計畫） | 真人／GAN／Diffusion 三組做 Kruskal-Wallis，事後比較用 Dunn + Holm，效果量用 Cliff's δ；另外做五個 subset 的版本 |
| 同來源比較（主要結論） | FFHQ vs StyleGAN、wiki vs text2img、wiki vs inpainting：Mann-Whitney U、Cliff's δ [95% CI]；wiki vs inpainting 另依 `pair_id` 做配對 Wilcoxon |
| 干擾因素 | 特徵與 `upscale`（DFF 裁切的放大倍率）、wiki 原圖 JPEG 品質的 Spearman 相關；有 `--pose` 時加上特徵與 `yaw_dev`、\|roll\| 的相關 |
| 只看正臉 | 有 `--pose` 時，同來源比較再只用 `pose_ok_15` 的圖做一次；效果量明顯變小代表原本的差異有一部分來自頭部姿勢 |
| 分數相關 | 三個模型的 `score_fake` 與各特徵在每個 subset 內做 Spearman 相關，再做 Holm 校正 |
| 圖 | 每個特徵一張五組 violin plot；全為正值且長尾很長的特徵（如 `shape_symmetry`、`proportion_typicality`）自動用 log10 刻度 |

兩個真人來源（FFHQ、wiki）本身差異很大，所以「真 vs 假」的結論以同來源比較為主。分數相關在 subset 內計算，因為該 subset 的真假標籤固定，避免把真假差異誤當成「特徵與分數相關」。

## 4. 目前的結果

正式 test 使用 WEI 的 140k 重疊稽核篩選後的清單（PR #12，2,302 張：992 真、1,310 假，清單 SHA-256 `24fedac1…`）。三模型沿用原始 2,500 張批次的逐圖分數，只保留清單內的 `sample_id`。2000 次 bootstrap。

| 組別 | 真 | 假 |
|---|---|---|
| GAN | 493（FFHQ） | 312（StyleGAN） |
| DFF_text2img | 499（wiki） | 499 |
| DFF_inpainting | 499（wiki） | 499 |

| 模型 | GAN | DFF_text2img | DFF_inpainting |
|---|---|---|---|
| CNNDetection | 0.922 [0.903, 0.938] | 0.519 [0.482, 0.555] | 0.681 [0.659, 0.705] |
| SyntheticSight | 1.000 [1.000, 1.000] | 0.476 [0.440, 0.513] | 0.556 [0.529, 0.583] |
| UnivFD | 0.903 [0.882, 0.923] | 0.798 [0.771, 0.825] | 0.894 [0.875, 0.912] |

1. **SyntheticSight**：在自己的訓練分布（FFHQ vs StyleGAN）上完美，但在 text2img 上接近隨機（AUC 0.476，CI 涵蓋 0.5）。
2. **UnivFD**：唯一能泛化到 Diffusion 的模型。在三個 DFF 組別上都顯著優於另外兩個模型，配對 bootstrap 的 AUC 差 CI 都不含 0，Holm 校正後 p < 0.001。
   - GAN 組 CNNDetection 與 UnivFD 沒有顯著差異：+0.019 [−0.007, +0.044]，Holm p = 0.140。
   - DFF_text2img 上 CNNDetection 比 SyntheticSight 高 0.043 [0.003, 0.081]，未校正 p = 0.036，Holm 校正後 p = 0.072，不視為顯著。
3. **inpainting 比 text2img 容易偵測**：三個模型都一樣。inpainting 的臉部常有明顯變形，而且是貼回原照片的。
4. **門檻**：官方門檻下，CNNDetection 幾乎全判為真（1,310 張假圖只抓到 14 張）；UnivFD 的 recall 也只有 0.35。改用 pilot Youden 門檻後，整體 balanced accuracy：CNNDetection 0.505 → 0.655、UnivFD 0.671 → 0.767；SyntheticSight 只從 0.635 到 0.655。結論是 AUC 可以排序，但分數沒有校準。
5. **壓縮格式**：wiki 只留 4:2:0 時，UnivFD 的結果幾乎不變（text2img 0.798 → 0.799）；CNNDetection 在 DFF 上略降（inpainting 0.681 → 0.645），但兩個 CI 有重疊。目前沒有證據顯示 chroma subsampling 是主要線索。
6. **頭部姿勢**：三組同來源比較都是假圖比較正面（正臉比例，yaw 門檻 0.15）：

   | 比較 | 真 → 假 | yaw 的 Cliff's δ | p |
   |---|---|---|---|
   | FFHQ vs StyleGAN | 65.2% → 78.1% | −0.11 | < 0.001（Fisher） |
   | wiki vs text2img | 52.9% → 82.8% | −0.38 | < 0.001 |
   | wiki vs inpainting | 52.9% → 60.1% | −0.11 | 0.026 |

   門檻換成 0.10、0.20 結論相同，只有 inpainting 在 0.20 時 p = 0.085。頭部傾斜（roll）在 wiki vs inpainting 沒有差異（p = 0.42），符合「同一張照片只重繪臉」的預期，可視為測量方法的驗證。inpainting 的小差異可能部分來自 ROI 失敗的排除（見下）。roll 只能在同來源內比較，因為 140k 經過對齊，wiki 沒有。

**ROI 失敗率**（姿勢分析定位，roi_v1，2,302 張；特徵表的數字見第 5 節）：inpainting 50/499（10.0%），FFHQ 1、StyleGAN 1、wiki 2、text2img 0。wiki vs inpainting 的 Fisher p < 0.001。所以 inpainting 的特徵統計是在「臉部定位得到的」子集上做的，被排除的多半是臉部變形最嚴重或頭轉最多的圖，報告中要註明這個選擇偏誤。

## 5. 臉部特徵分析

輸入：DA 的 `features.csv`（`face_features_v1`、`roi_v1`，比例參考組為 pilot 的 200 張真人照），2,302 張清單，1000 次 bootstrap。完整表格在 [`docs/validation/features_stats/summary.md`](validation/features_stats/summary.md)。

**總結：大部分「假圖比較完美」的差異來自拍攝條件（頭有沒有轉、照片有沒有被放大），不是臉本身。唯一穩定支持「太完美」假設的是 StyleGAN 的五官比例。**

以下 δ 是 Cliff's delta（假 − 真），p 是 Holm 校正後的 Mann-Whitney U。「只看正臉」是只用 `pose_ok_15` 的圖重做一次。

### 5.1 對稱度：假臉比較對稱，主要是因為比較常正對鏡頭

| 比較 | 特徵 | 全部 δ | 只看正臉 δ |
|---|---|---|---|
| FFHQ vs StyleGAN | shape_symmetry（越低越對稱） | −0.17 [−0.24, −0.09]，p < 0.001 | −0.06，p = 1 |
| FFHQ vs StyleGAN | image_symmetry（越高越對稱） | +0.19 [+0.11, +0.27]，p < 0.001 | +0.15 [+0.05, +0.25]，p = 0.041 |
| wiki vs text2img | shape_symmetry | −0.36 [−0.42, −0.29]，p < 0.001 | −0.07，p = 1 |
| wiki vs text2img | image_symmetry | +0.15 [+0.07, +0.21]，p < 0.001 | −0.003，p = 1 |
| wiki vs inpainting | 兩者 | 無差異 | 無差異 |

- `shape_symmetry` 與頭部左右轉動 `yaw_dev` 的相關在五個 subset 都是 ρ = 0.87–0.97。這個指標測到的幾乎就是頭轉了多少：臉轉向一邊時，左右兩半在照片上本來就不一樣大。
- 只看正臉後，Diffusion 的對稱度差異完全消失；StyleGAN 只剩像素層面的 `image_symmetry` 還有小差異。
- 所以「假臉比較對稱」主要是「AI 比較常生成正臉」（第 4 節第 6 點）。

### 5.2 皮膚平滑度：方向與假設相反，而且主要反映照片清晰度

| 比較 | skin_smoothness δ（越低越平滑） | 只看正臉 |
|---|---|---|
| FFHQ vs StyleGAN | −0.14 [−0.22, −0.06]，p = 0.010 | −0.10，p = 0.55 |
| wiki vs text2img | **+0.16** [+0.09, +0.23]，p < 0.001（臉頰 +0.24） | +0.11，p = 0.27（臉頰 +0.18，p = 0.002） |
| wiki vs inpainting | −0.02，p = 1（額頭 −0.19，p < 0.001） | 額頭 −0.23，p < 0.001 |

- text2img 的皮膚紋理比 wiki 真人照片**更多**，不是更平滑。
- 三個 Laplacian variance 指標與 `upscale`（DFF 裁切時的放大倍率）的相關是 ρ = −0.51 到 −0.71：被放大越多的照片越模糊，看起來就越「平滑」。這些指標主要在測照片解析度，不是皮膚質感。
- inpainting 的額頭比較平滑，在只看正臉時仍然顯著，比較像重繪區域本身的痕跡。

### 5.3 膚色均勻度：Diffusion 假圖反而比較不均勻

- **wiki vs text2img**：skin_tone_uniformity δ = +0.51 [+0.45, +0.57]，臉頰 +0.55，只看正臉仍為 +0.49（p < 0.001）。這是所有特徵中最大、最穩定的差異：SD 生成的臉光影對比較強、顏色變化較大。
- wiki vs inpainting：+0.21 [+0.14, +0.28]，只看正臉 +0.24，都顯著。
- FFHQ vs StyleGAN：−0.13，StyleGAN 稍均勻，但只看正臉後不顯著（p = 0.42）。

### 5.4 五官比例：StyleGAN 真的「太標準」

- **FFHQ vs StyleGAN**：proportion_typicality δ = −0.21 [−0.29, −0.14]，只看正臉 −0.20 [−0.29, −0.11]，p = 0.001。StyleGAN 的五官位置比真人更接近平均比例，而且不受頭部姿勢影響。這是唯一穩定支持「太完美」假設的結果。
- **wiki vs inpainting**：+0.50 [+0.44, +0.56]，只看正臉 +0.60。重繪後五官位置偏離正常比例。
- wiki vs text2img：無顯著差異。

**ROI 失敗**：特徵表中 inpainting 51/499（10.2%）定位失敗，wiki 2/499，Fisher p < 0.001。姿勢分析是另外定位的，為 50 張。和 5.4 一致：有些 inpainting 的臉被重繪到連臉部偵測都找不到，所以 inpainting 的特徵統計會低估真正的變形程度。兩者差的 1 張是 `inpainting_275d2d0881`：特徵表判為 `out_of_bounds`，姿勢分析定位成功，應是特徵點剛好落在影像邊緣，在不同執行環境下座標的微小差異造成判定不同。差 1 張不影響統計結論。

### 5.5 模型分數與特徵的關係

在每個 subset 內（真假固定）計算 `score_fake` 與特徵的 Spearman 相關：

| 模型 | wiki（真） | text2img | inpainting |
|---|---|---|---|
| CNNDetection | skin_smoothness ρ = −0.48 | −0.48 | −0.46 |
| SyntheticSight | −0.28 | −0.43 | −0.13 |
| UnivFD | −0.18 | −0.47 | −0.15 |

（以上 Holm p 皆 < 0.05。負相關＝照片越平滑／模糊，判為假的分數越高。）

- **CNNDetection**：照片越模糊，越容易被判成假的，**連真人 wiki 照片也一樣**。它對「照片清不清楚」很敏感。text2img 其實比 wiki 清晰（5.2），這解釋了它在 DFF_text2img 的 AUC 只有 0.519。
- **SyntheticSight**：同樣的模式，在 text2img 最強。
- **UnivFD**：在 text2img 也有相關，但在真人 wiki 上弱很多，比較不會因為照片模糊就把真人判成假的，與它在 DFF 表現最好一致。另外在 StyleGAN 內，臉越正、越對稱，分數越高（shape_symmetry ρ = −0.33）。
- 這些是相關，不是因果；而且平滑度本身與 `upscale` 高度相關。最保守的說法是：CNNDetection 和 SyntheticSight 的分數受照片解析度／放大程度強烈影響。

### 5.6 限制

- Kruskal-Wallis 三組比較（`kruskal.csv`）只作參考：「真人」組混合了 FFHQ 和 wiki，兩者解析度不同，組間差異大多是資料集差異（例如額頭平滑度 ε² = 0.19）。主要結論以同來源比較為準。
- `shape_symmetry` 沒有校正 yaw，所以應該搭配只看正臉的結果解讀。
- 平滑度指標與 `upscale` 綁在一起，無法單獨解釋為皮膚質感。

