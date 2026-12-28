# 顏色 TCAV 正式測試

定版測試集共 2,302 張原圖（992 真、1,310 假）。CNNDetection 用 layer2，SyntheticSight 用 layer3，UnivFD 用 block17 的 Patch 與 CLS。兩條 CAV 均沿用 120 張 Pilot 訓練圖凍結的原圖到強調色方向。皮膚和臉外操作配對有效像素面積及色度變動量。

TCAV 正向比例是沿 CAV 移動時判假 logit 上升的原圖比率。平均方向導數保留正負，平均絕對導數量的是反應大小。導數尺度依模型和表徵而異。正式測試只投影原圖梯度，修改後圖片的分數屬於先前 Pilot。

每組用 999 次 Pilot 群組成對標籤置換、199 條隨機單位方向。Holm 校正在各指標的八個全體比較內分別做。30 次 Pilot 訓練群組重抽樣的區間固定正式測試集，只呈現更換訓練組後 CAV 方向變動帶來的不確定性。

| 模型與表徵 | CAV | TCAV 正向 | Pilot 重抽樣區間 | 置換中央 95% | 隨機方向中央 95% | 比例 p／校正 p | 平均導數／校正 p | 平均絕對導數／校正 p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CNNDetection layer2 | 皮膚色度均勻度 | 17.51% | 0.1%–47.0% | 0.0%–99.9% | 0.0%–100.0% | 0.607／1.000 | -3.3571／1.000 | 4.0125／1.000 |
| CNNDetection layer2 | 背景色度均勻度 | 95.74% | 88.8%–99.6% | 0.2%–99.9% | 0.0%–100.0% | 0.315／1.000 | +8.3615／0.696 | 8.6611／0.642 |
| SyntheticSight layer3 | 皮膚色度均勻度 | 53.65% | 5.9%–83.8% | 0.2%–99.8% | 0.3%–99.8% | 0.962／1.000 | +0.03401／1.000 | 0.18659／1.000 |
| SyntheticSight layer3 | 背景色度均勻度 | 2.95% | 0.3%–89.0% | 0.2%–99.8% | 0.3%–99.8% | 0.465／1.000 | -0.39896／1.000 | 0.40403／1.000 |
| UnivFD block17_patch | 皮膚色度均勻度 | 78.11% | 61.1%–87.3% | 12.0%–87.9% | 12.0%–86.5% | 0.207／1.000 | +0.011201／0.850 | 0.014481／0.780 |
| UnivFD block17_patch | 背景色度均勻度 | 67.72% | 44.3%–91.6% | 11.3%–89.0% | 12.0%–86.5% | 0.482／1.000 | +0.0056345／1.000 | 0.010686／1.000 |
| UnivFD block17_cls | 皮膚色度均勻度 | 91.23% | 78.1%–97.2% | 5.6%–92.5% | 7.5%–93.1% | 0.086／0.602 | +0.26805／0.504 | 0.28364／0.504 |
| UnivFD block17_cls | 背景色度均勻度 | 93.96% | 85.3%–99.2% | 6.3%–93.1% | 7.5%–93.1% | 0.046／0.368 | +0.29334／0.368 | 0.30322／0.392 |

分來源的 TCAV 正向比例為描述性結果。

| 模型與表徵 | CAV | FFHQ | StyleGAN | Wiki | 文字生圖 | 局部重繪 |
|---|---|---:|---:|---:|---:|---:|
| CNNDetection layer2 | 皮膚色度均勻度 | 12.6% | 23.4% | 14.2% | 19.0% | 20.4% |
| CNNDetection layer2 | 背景色度均勻度 | 100.0% | 100.0% | 93.0% | 96.6% | 90.8% |
| SyntheticSight layer3 | 皮膚色度均勻度 | 53.1% | 87.5% | 56.3% | 32.3% | 51.7% |
| SyntheticSight layer3 | 背景色度均勻度 | 5.7% | 7.4% | 1.6% | 0.8% | 1.0% |
| UnivFD block17_patch | 皮膚色度均勻度 | 73.0% | 78.5% | 73.9% | 82.8% | 82.4% |
| UnivFD block17_patch | 背景色度均勻度 | 71.6% | 80.1% | 58.7% | 69.3% | 63.5% |
| UnivFD block17_cls | 皮膚色度均勻度 | 93.1% | 94.2% | 86.0% | 92.0% | 92.0% |
| UnivFD block17_cls | 背景色度均勻度 | 88.0% | 98.7% | 93.0% | 95.2% | 96.6% |

三個模型的原圖分數與既有正式推論核對，最大絕對機率差為 6.9e-07。梯度來源、權重與對照檔案雜湊收錄於 `run_info.json`。

## 結果與重現

[正式結果表](validation/color_tcav/formal_summary.csv)、[執行紀錄](validation/color_tcav/run_info.json)、[Pilot 報告](COLOR_SYMMETRY_PILOT.md)與 [Pilot CAV 結果](validation/color_tcav/cav_summary.csv)記錄本次主要結果。這是看過少量 Pilot 預覽後選定操作的探索性分析。Pilot 的 40 張留出圖亦用於評估 CAV，正式測試集與 CAV 訓練組經身分、配對與近重複影像檢查。

在專案根目錄，安裝模型與特徵分析所需依賴並備妥團隊共用影像、模型權重及既有 TCAV 快取後，依序執行：

```bash
python -m experiments.features.color_symmetry_preview
python -m experiments.features.color_symmetry_pilot
python -m experiments.features.color_symmetry_cav cnndetection
python -m experiments.features.color_symmetry_cav syntheticsight
python -m experiments.features.color_symmetry_cav univfd
python -m experiments.features.color_symmetry_cav analyze
python -m experiments.features.color_tcav_test gradients
python -m experiments.features.color_tcav_test controls
python -m experiments.features.color_tcav_test score
```

Pilot 的分組、排除條件與隨機種子見 [cohort.csv](validation/color_tcav/cohort.csv) 和 [cohort_info.json](validation/color_tcav/cohort_info.json)。正式結果使用的 Pilot 影像編輯、模型中間層快取、CAV 和梯度檔保存在 `results/color_symmetry_pilot/`、`results/color_tcav_test/`、`results/tcav_test/` 與 `results/tcav_univfd/`，這些大型產物未納入 Git。正式計分會檢查這些快取的雜湊與測試影像順序，請使用執行紀錄所列的相同產物。首次重建快取時亦需具備先前 TCAV 所用模型與權重，跨環境重新產生的數值與雜湊可能不同。
