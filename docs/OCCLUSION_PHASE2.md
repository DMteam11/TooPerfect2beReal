# 第二階段：遮擋與平滑（HSIANG）

**負責人**：HSIANG
**程式位置**：`experiments/occlusion/`、`tools/merge_perturbations.py`、`tools/visualize_occlusion.py`
**分支**：`hsiang/occlusion-analysis`

## 1. 問題與實驗架構

**問題**：模型判斷真假時，是否依賴人會注意的臉部特徵（眼、嘴、鼻、皮膚等）？

做法是改動某個區域，看假圖分數怎麼變，並和對照比較。

| 步驟 | 要回答的問題 | 做法 | 結果 |
|---|---|---|---|
| 主要比較 | 改動該部位，影響是否和改別處不同？ | 灰階遮擋：部位對同形狀的隨機位置；平滑：皮膚對背景 | 9.2–9.4 |
| 檢查填法 | 結果會不會只是灰色塊造成的？ | 同樣的位置再用模糊、均色、inpaint | 9.5 |
| 檢查對照位置 | 結果會不會取決於隨機位置落在哪裡？ | 隨機位置分成臉內與臉外 | 9.6 |
| 真假分辨力 | 遮住部位後還分不分得出真假？ | 遮擋後的 ROC-AUC 與判定變化 | 9.7 |

| 項目 | 狀態 |
|---|---|
| pilot 600 張（灰階與 strong 平滑，三模型） | 完成，只用來確認流程與門檻，本文件不引用其結果 |
| 正式 2,302 張：全部遮擋與 strong 平滑（三模型） | 完成，1,381,200 列通過檢查，ROI 失敗 54 張 |
| 正式 2,302 張：light、medium 平滑（三模型） | 完成，110,496 列通過檢查 |
| 結果分析 | 完成，主要發現見第 8 節 |

`results/` 不進 git，逐圖結果檔另外放在小組共用雲端。

程式分工（`experiments/occlusion/`）：

| 檔案 | 內容 |
|---|---|
| `perturb_v2.json` | 所有要跑的項目 |
| `roi.py`、`roi_v1.json` | 臉部遮罩與任意位置的隨機對照（與組員共用） |
| `regions.py` | 九個區域、臉內與臉外對照、平滑權重 |
| `perturb.py` | 四種填法與平滑 |
| `run.py` | 執行 |
| `stats.py`、`analyze.py`、`plots.py`、`cross_check.py` | 統計方法、表格、圖、與組員交叉核對 |

## 2. 區域與對照

| 區域 | 定義 |
|---|---|
| `eyes`、`mouth`、`cheeks` | `roi_v1` 的遮罩 |
| `nose` | `roi_v1` 設定檔的鼻子點位凸包，外擴像素與眼、嘴相同 |
| `forehead` | DA 的 `forehead_mask()`，與 `roi_v1` 的 background、皮膚分割取交集；有效像素不足時不產生 |
| `left_half`、`right_half` | 臉部中以雙眼中點為界的左右兩半 |
| `skin` | `cheeks ∩ 可見皮膚` ∪ 可見額頭，與 DA 的實驗相同 |
| `background` | `roi_v1` 的 background，扣掉可見皮膚與額頭的幾何範圍，與 DA 的實驗相同 |

遮擋的對照是把**同一個遮罩**平移到隨機位置，形狀與面積不變：

| 代號 | 位置 | 適用區域 |
|---|---|---|
| `ctl` | 影像內任一處，不與原部位重疊 | 皮膚、背景以外的 7 個 |
| `in` | 至少 90% 在臉部範圍內 | 眼、嘴、鼻、額頭 |
| `out` | 至多 10% 在臉部範圍內 | 眼、嘴、鼻、額頭 |

- 臉頰與左右半臉在臉內平移多半會蓋到自己，所以不做臉內、臉外。
- 皮膚與背景面積太大，放不下不重疊的位置，沒有隨機對照。
- 臉部範圍是 `roi_v1` 的 background 的補集，只到眉毛，所以額頭本身算在臉外。
- 每個位置的種子由圖、區域與對照種類決定，可重現；四種填法使用完全相同的位置。

## 3. 改圖方法與參數

**遮擋**（9 個區域都做四種填法）

| 填法 | 代號 | 做法 |
|---|---|---|
| 灰階 | `127` | 填灰階 127 |
| 模糊 | `blur12` | 整張圖做 Gaussian 模糊（半徑 12），取遮罩內的像素 |
| 均色 | `ring` | 填遮罩外約 3–8 像素一圈的平均色 |
| inpaint | `inpaint` | OpenCV Telea（半徑 5），由周圍像素往內推估 |

**平滑**（`skin` 為實驗組，`background` 為對照組）

依 DA 的正式設定，見 `da/tcav` 分支的 `docs/TCAV_EXPERIMENTS.md`。

| 方法 | light、medium | strong |
|---|---|---|
| `frequency`（頻帶衰減）：Gaussian 亮度差 | σ 0.5 與 σ 2.5 | σ 0.5 與 σ 3.5 |
| `bilateral`（雙邊濾波）：直徑、色彩 σ、空間 σ | 13、0.045、3 | 17、0.09、5 |
| 混合權重 | 0.35、0.65 | 1.0 |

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

設定檔格式見 `configs/occlusion.smoke.local.json`，`experiment` 填 `occlusion`，`split` 填 `pilot` 或 `test`。light、medium 平滑的 `experiment` 填 `occlusion_strength`。所有項目都列在 `experiments/occlusion/perturb_v2.json`。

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

`perturbation_id` 格式為 `區域|位置|方法|強度`，位置為 `real`、`ctl`、`in`、`out`，遮擋的「強度」為填法代號。例如 `eyes|real|occlude|127`、`nose|in|occlude|inpaint`、`skin|real|frequency|strong`、`background|ctl|bilateral|strong`。

每張圖 100 組改動（遮擋 96 組 + strong 平滑 4 組），light、medium 平滑另有 8 組，各乘兩組門檻。ROI 失敗、區域無效或對照放不下時，該列保留但分數留空。

## 7. 測試

```
python -m unittest tests.test_occlusion tests.test_occlusion_regions tests.test_occlusion_run tests.test_merge_perturbations tests.test_occlusion_analyze
```

目視檢查遮罩、隨機位置、填法與平滑：

```
python -m tools.visualize_occlusion --manifest data/pilot_manifest.csv --split pilot --count 4 --out results/review_occlusion
```

## 8. 主要發現

**結論：沒有足夠證據顯示三個模型主要依賴人會注意的臉部部位。** 改動部位確實會改變分數，但多數結果換一種填法就不一樣，而且遮隨機位置也常有同方向的變化。分數變化大，不能直接解讀成「模型在看那個部位」。

1. **只看灰階與平滑時，部位和對照有差，但沒有共同規律。** 變動幅度比遮隨機位置大的，UnivFD 是額頭與右半臉，SyntheticSight 是鼻與臉頰，CNNDetection 則一個都沒有（9.3）。
2. **換填法後，多數結論不穩定。** 21 組「模型 × 部位」中，四種填法判定一致的只有 7 組，9 組會出現相反的結果，其餘 5 組有些填法看不出差異（9.5）。
3. **原因之一是模型對「被遮擋」本身就有反應。** 不管遮部位或隨機位置，UnivFD 平均偏假，SyntheticSight 平均偏真，CNNDetection 則看填法。部位與隨機的差是疊在這個整體反應上的（9.5）。
4. **隨機位置落在臉內或臉外，影響也不同。** CNNDetection 多半臉外較大，SyntheticSight 多半臉內較大，UnivFD 看填法。以臉內或臉外為對照時，48 組比較中有 7 組結論相反（9.6）。
5. **FFHQ vs StyleGAN 上，遮單一部位後兩個 CNN 的 AUC 幾乎不變**；UnivFD 由 0.90 降到約 0.76–0.80（9.7）。

不完全符合上述結論的地方：

- **UnivFD 的眼**：四種填法下，遮眼的 AUC 都比遮隨機位置低約 0.09–0.11。眼的分數幅度雖不穩定，但這項結果穩定。
- **四種填法下幅度都大於任意隨機位置的部位**：SyntheticSight 的鼻，UnivFD 的額頭、右半臉。其中 SyntheticSight 遮鼻後 AUC 仍約 1.00。
- **UnivFD、CNNDetection 的皮膚平滑**：皮膚比背景更往假，且差距隨強度擴大（9.4）。但兩邊原本的紋理不同，實際磨掉的量也不同，不能直接歸因於皮膚。

模型可能使用哪些其他線索，由 WEI 的實驗說明，不在本文件範圍。

## 9. 結果

### 9.1 分析方法

- `delta = 改後分數 − 原圖分數`。
- **單位**：本節內文與圖的分數變化以百分點表示（假圖分數乘 100，滿分 100，下稱「分」）。CNNDetection 的 logit 值不換算。`docs/validation/occlusion/` 的 CSV 維持 0–1。
- 配對差：遮擋為「指定區域 − 隨機位置」，平滑為「皮膚 − 背景」，只用兩邊都有分數的圖。
- 變動幅度：不分升降，比較兩邊 `|delta|` 的平均差。
- 9.2、9.3 與附加檢查（9.8–9.11）的遮擋都是灰階；四種填法的比較在 9.5–9.7。
- 95% CI 為 percentile bootstrap，2,000 次、種子 2026，以 `identity_key` 為抽樣單位。
- Wilcoxon signed-rank 加 Holm 校正，每個模型與尺度內，遮擋與平滑各為一族。樣本大，p 值只作輔助。
- CNNDetection 分數多接近 0，另算 logit 尺度。有 4 筆分數（背景模糊）進位成 1，以小於 1 的最大 float32 計算；沒有等於 0 的分數，極小值不截斷。
- 有效張數：多數遮擋配對 2,241–2,248；額頭 2,112（與臉外對照配對時 1,775）；平滑 2,111。

### 9.2 灰階與平滑：總覽與翻轉率

![各擾動的平均分數變化](figures/occlusion_delta_heatmap.png)

![翻轉率，pilot_youden](figures/occlusion_flip_rates_pilot_youden.png)

翻轉率分兩個方向，分母是原圖被模型判為該類的張數（不是實際標籤）。`pilot_youden` 下的幾個例子：

| 模型 | 遮背景 | 遮皮膚 |
|---|---|---|
| CNNDetection | 判真→假 557／1,058；判假→真 229／1,190 | 判假→真 685／1,189 |
| SyntheticSight | 判假→真 650／701 | 判假→真 500／701 |
| UnivFD | 判真→假 950／961 | 判真→假 900／960 |

背景影響大，表示模型的反應不只來自臉；但背景面積大且沒有對照，不能據此說背景比臉重要。

官方門檻的版本見 [翻轉率（official）](figures/occlusion_flip_rates_official.png)。該門檻下 CNNDetection 只判約 14 張為假，其「判假→真」比例不宜引用。

### 9.3 灰階遮擋：指定區域與隨機位置

本節為灰階遮擋。各模型的圖見 9.9，其中「All images」欄是下表的結果。

平均配對差（\* 表示 95% CI 含 0）：

| 區域 | CNNDetection（logit） | SyntheticSight | UnivFD |
|---|---|---|---|
| 眼 | +0.75 | −0.5\* | −18.4 |
| 嘴 | +1.41 | +1.2 | −21.2 |
| 鼻 | +1.39 | −4.4 | −12.6 |
| 臉頰 | +0.66 | −1.8 | −11.3 |
| 額頭 | +1.38 | +0.6\* | +12.2 |
| 左半臉 | +2.11 | +6.9 | −7.8 |
| 右半臉 | +1.57 | +8.4 | +2.7 |

- 差值表示「和遮別處不同」，不能直接讀成該區域比較重要。UnivFD 遮眼、嘴、鼻時，分數變化比遮隨機區塊**小**。
- CNNDetection 遮臉部區域時，分數下降都比遮隨機區塊少。換成分數的差值很小（最大約 0.3 分）。
- SyntheticSight 的中位數差都很接近 0，平均值由少數圖片拉動。臉頰的平均差為負，中位數卻略正（67% 的圖為正）。

#### 各部位對分數的影響大小

回答「遮哪裡對哪個模型的分數影響較大」。比較**不分升降的平均變動幅度** `|delta|`，遮部位減遮同形狀隨機區塊，95% CI 不含 0 才列為較大或較小。

| 模型 | 比遮別處大 | 比遮別處小 | 看不出差異 |
|---|---|---|---|
| UnivFD（分） | 額頭 +4.5、右半臉 +3.2 | 嘴 −12.3、臉頰 −8.3、眼 −7.8、鼻 −4.7、左半臉 −4.0 | 無 |
| SyntheticSight（分） | 鼻 +4.2、臉頰 +2.2 | 右半臉 −2.9、左半臉 −2.2、額頭 −2.2 | 眼、嘴 |
| CNNDetection（logit） | 無 | 左半臉 −1.89、右半臉 −1.56、額頭 −1.38、嘴 −1.19、鼻 −0.92、臉頰 −0.60、眼 −0.12 | 無 |

- 這是「分數對該位置敏感的程度」，不代表模型靠該部位辨識假圖。較小也不代表沒有影響，例如 UnivFD 遮眼睛仍平均變動 17.6 分。
- 各部位面積不同，只能和自己的對照比，不能跨部位排名。
- 這些判定換填法後未必成立，見 9.5。
- 完整數值見 `magnitude_stats.csv`。

### 9.4 平滑：皮膚與背景、強度對照

![平滑強度對照](figures/occlusion_smoothing_strength.png)

平均配對差「皮膚 − 背景」（頻帶／雙邊），所有 95% CI 都不含 0：

| 模型 | light | medium | strong |
|---|---|---|---|
| CNNDetection（logit） | +0.25／+0.24 | +0.56／+0.42 | +1.24／+0.87 |
| SyntheticSight | −0.7／−0.9 | −1.9／−1.9 | −4.2／−3.5 |
| UnivFD | +1.8／+1.5 | +3.9／+3.6 | +4.9／+5.1 |

- 背景的反應也隨強度上升（SyntheticSight、CNNDetection、UnivFD 皆往假），不能只看皮膚。SyntheticSight 的皮膚往真、背景往假。
- light、medium 只差混合權重，strong 另換了較強的濾波參數，所以這不是單一變因的劑量反應。
- UnivFD 在 medium 到 strong 增幅變小，兩者的頻帶 CI 重疊。
- strong 的皮膚與背景對照圖見 9.9 各模型圖的下面兩列。

### 9.5 換成其他填法

#### 部位與隨機位置的變動幅度

數值為 `|遮部位的變化| − |遮任意隨機位置的變化|`。**大**、**小**表示 95% CI 不含 0，**無**表示含 0。CNNDetection 為 logit，另兩個為分，不能跨模型比大小。

| 模型 | 部位 | 灰階 | 模糊 | 均色 | inpaint | 四種填法 |
|---|---|---|---|---|---|---|
| CNNDetection | 眼 | −0.12 小 | +0.30 大 | −0.22 小 | +0.34 大 | 相反 |
| CNNDetection | 嘴 | −1.19 小 | −0.19 小 | −1.02 小 | +0.13 大 | 相反 |
| CNNDetection | 鼻 | −0.92 小 | −0.26 小 | −0.72 小 | −0.05 小 | 一致 |
| CNNDetection | 臉頰 | −0.60 小 | −0.24 小 | −0.02 無 | +0.04 無 | 部分不顯著 |
| CNNDetection | 額頭 | −1.38 小 | −0.48 小 | −1.52 小 | +0.07 無 | 部分不顯著 |
| CNNDetection | 左半臉 | −1.89 小 | +0.04 無 | −1.83 小 | +0.45 大 | 相反 |
| CNNDetection | 右半臉 | −1.56 小 | −0.31 小 | −1.90 小 | −0.54 小 | 一致 |
| SyntheticSight | 眼 | +0.15 無 | +2.08 大 | +0.30 無 | +2.32 大 | 部分不顯著 |
| SyntheticSight | 嘴 | +0.10 無 | +0.88 大 | −0.56 小 | +1.76 大 | 相反 |
| SyntheticSight | 鼻 | +4.25 大 | +2.67 大 | +1.32 大 | +1.29 大 | 一致 |
| SyntheticSight | 臉頰 | +2.15 大 | +1.29 大 | −0.47 無 | +1.35 大 | 部分不顯著 |
| SyntheticSight | 額頭 | −2.16 小 | −3.75 小 | −2.41 小 | +0.01 無 | 部分不顯著 |
| SyntheticSight | 左半臉 | −2.17 小 | −1.21 小 | −1.39 小 | +3.65 大 | 相反 |
| SyntheticSight | 右半臉 | −2.93 小 | −2.01 小 | −2.45 小 | +3.80 大 | 相反 |
| UnivFD | 眼 | −7.82 小 | −8.79 小 | −7.94 小 | +12.21 大 | 相反 |
| UnivFD | 嘴 | −12.32 小 | −5.08 小 | −6.45 小 | −4.56 小 | 一致 |
| UnivFD | 鼻 | −4.71 小 | −4.83 小 | +2.27 大 | +13.90 大 | 相反 |
| UnivFD | 臉頰 | −8.27 小 | −6.85 小 | −4.81 小 | −6.68 小 | 一致 |
| UnivFD | 額頭 | +4.49 大 | +18.51 大 | +4.46 大 | +9.50 大 | 一致 |
| UnivFD | 左半臉 | −4.01 小 | +4.77 大 | −0.98 無 | +4.25 大 | 相反 |
| UnivFD | 右半臉 | +3.17 大 | +6.96 大 | +2.65 大 | +5.21 大 | 一致 |

![四種填法：部位與隨機位置的幅度差](figures/occlusion_fill_magnitude.png)

- **一致的 7 組**：CNNDetection 鼻、右半臉（小）；SyntheticSight 鼻（大）；UnivFD 嘴、臉頰（小），額頭、右半臉（大）。
- **出現相反結果的 9 組**：幾乎都是 inpaint 為「大」、其他填法為「小」。例外是 UnivFD 鼻（均色也為大）、左半臉（模糊也為大），以及 CNNDetection 眼（模糊也為大）、SyntheticSight 嘴（模糊也為大）。
- 沒有一個部位在四種填法下都對三個模型為「大」。

#### 為什麼會變

同一個部位換填法，分數移動的方向與大小：

![同一部位換四種填法的分數變化](figures/occlusion_fill_change.png)

7 個部位的平均分數變化（正為偏假，負為偏真），和同填法的隨機位置並列：

| 模型 | 位置 | 灰階 | 模糊 | 均色 | inpaint |
|---|---|---|---|---|---|
| CNNDetection | 部位 | −2.63 | +0.37 | −3.05 | −1.03 |
| CNNDetection | 隨機 | −3.95 | −0.52 | −4.18 | −0.81 |
| SyntheticSight | 部位 | −7.94 | −6.86 | −6.11 | −6.66 |
| SyntheticSight | 隨機 | −9.43 | −7.75 | −8.25 | −4.13 |
| UnivFD | 部位 | +13.02 | +24.40 | +14.77 | +35.15 |
| UnivFD | 隨機 | +21.06 | +25.59 | +17.84 | +31.65 |

- **UnivFD 偏假**：28 格（7 部位 × 4 填法）中 27 格往假，只有灰階遮鼻略往真。inpaint 平均最多。
- **SyntheticSight 偏真**：28 格全部往真。眼、嘴、鼻、額頭、臉頰以灰階最多，左右半臉以 inpaint 最多。
- **CNNDetection 看填法**：灰階與均色全部往真；模糊與 inpaint 較小，方向不固定。
- 遮隨機位置的平均方向大多和遮部位相同（CNNDetection 的模糊是例外）。所以分數移動有一部分是模型對遮擋本身的反應，不是該部位特有的。
- 隨機位置的影響也會隨填法改變，因此判定會變，不一定是部位的影響變了。例如 SyntheticSight 的眼由灰階換成 inpaint，判定由「無」變「大」，但遮眼本身的平均幅度其實變小（7.3 → 4.3 分），是隨機位置降得更多（7.1 → 2.0 分）。

兩兩填法的差與 CI 見 `fill_differences.csv`。

### 9.6 臉內與臉外的隨機位置

任意隨機位置可能落在臉上，也可能落在背景。以下比較兩者的影響：`|臉內變化| − |臉外變化|`，「大」表示遮臉內影響較大。部位欄是指借用該部位的形狀與面積。

| 模型 | 部位 | 灰階 | 模糊 | 均色 | inpaint |
|---|---|---|---|---|---|
| CNNDetection | 眼 | −0.43 小 | −0.15 小 | −0.46 小 | −0.06 小 |
| CNNDetection | 嘴 | −0.37 小 | −0.15 小 | −0.15 小 | −0.07 小 |
| CNNDetection | 鼻 | −0.25 小 | −0.27 小 | −0.19 小 | −0.10 小 |
| CNNDetection | 額頭 | +0.29 大 | −0.21 小 | +0.72 大 | −0.09 小 |
| SyntheticSight | 眼 | +2.90 大 | +0.78 大 | −0.34 無 | +0.62 大 |
| SyntheticSight | 嘴 | +3.02 大 | +2.43 大 | +1.87 大 | +0.71 大 |
| SyntheticSight | 鼻 | +3.22 大 | +1.42 大 | +1.28 大 | +0.27 無 |
| SyntheticSight | 額頭 | +5.28 大 | +4.48 大 | +4.40 大 | +0.87 大 |
| UnivFD | 眼 | −9.46 小 | −0.64 無 | −4.63 小 | +3.92 大 |
| UnivFD | 嘴 | −8.98 小 | −2.93 小 | −4.47 小 | +14.25 大 |
| UnivFD | 鼻 | −1.06 小 | +6.62 大 | +1.07 無 | +17.04 大 |
| UnivFD | 額頭 | −16.35 小 | −10.72 小 | −13.05 小 | −0.79 無 |

- **CNNDetection**：16 格中 14 格是臉外影響較大。
- **SyntheticSight**：16 格中 14 格是臉內影響較大，另外 2 格看不出差異。
- **UnivFD**：灰階全部是臉外較大；inpaint 在眼、嘴、鼻則是臉內較大。

所以選哪種對照會影響結論。部位分別與臉內、臉外對照比較，48 組中：

| 結果 | 組數 | 哪些 |
|---|---|---|
| 判定相同 | 31 | |
| 只差在顯著與否 | 10 | |
| 結論相反 | 7 | CNNDetection 眼（灰階、均色）；SyntheticSight 眼（灰階）、嘴（灰階、模糊）；UnivFD 額頭（灰階、均色） |

完整數值見 `magnitude_stats.csv` 的 `contrast` 欄（`real-in`、`real-out`、`in-out`）。

### 9.7 遮擋後的真假分辨力

AUC 只看真圖與假圖的分數排序，不受整體偏假或偏真影響。下表為 FFHQ vs StyleGAN，7 個部位的平均：

| 模型（原圖） | 位置 | 灰階 | 模糊 | 均色 | inpaint |
|---|---|---|---|---|---|
| CNNDetection（0.92） | 部位 | 0.919 | 0.919 | 0.920 | 0.922 |
| CNNDetection（0.92） | 隨機 | 0.902 | 0.906 | 0.902 | 0.912 |
| SyntheticSight（1.00） | 部位 | 0.998 | 0.999 | 0.999 | 0.999 |
| SyntheticSight（1.00） | 隨機 | 0.999 | 0.999 | 0.999 | 0.999 |
| UnivFD（0.90） | 部位 | 0.765 | 0.776 | 0.756 | 0.801 |
| UnivFD（0.90） | 隨機 | 0.798 | 0.837 | 0.792 | 0.855 |

- **兩個 CNN 幾乎不變**：遮單一臉部部位後，排序大致沒亂。這也可能是模型改用其他部位的線索，不代表該部位完全沒用到。
- **UnivFD 明顯下降**，但遮隨機位置同樣會下降。四種填法都比隨機低的部位是眼、左半臉、右半臉。
- **遮背景時三個模型都下降**（CNNDetection 降約 0.27–0.31、SyntheticSight 0.09–0.29、UnivFD 0.27–0.37）。背景面積大又沒有隨機對照，不能據此說背景比臉重要。
- text2img 與 inpainting 兩組中，SyntheticSight 與 text2img 上的 CNNDetection 原本就接近亂猜，不解讀。各部位與各來源的數值見 `occluded_auc.csv`。

判定的變化和整體偏移方向一致。`pilot_youden` 下 7 個部位平均，UnivFD 把原本判對的真圖改判為假的比例為 75–82%；SyntheticSight 把原本判對的假圖改判為真為 23–29%；CNNDetection 對假圖則隨填法由 4%（模糊）到 22%（均色）。

### 9.8 附加檢查：不同來源的分數變化

![各來源的平均分數變化](figures/occlusion_change_by_group.png)

同一改動在五組來源上的平均變化（未扣隨機對照）。

- **UnivFD**：遮臉部區域與背景時，真圖兩組升得比假圖三組多（遮背景 +71、+67 對 +41 到 +51）。平滑相反，假圖升得多（皮膚 +25 到 +35 對 +7 到 +12）；背景平滑也有同樣情形，所以不是皮膚特有。
- **SyntheticSight**：StyleGAN 和其他組差很多（遮背景 −93），FFHQ 幾乎為 0。這和原分數高低有關：StyleGAN 原本接近 100 分，FFHQ 原本接近 0。
- **CNNDetection**：分數多接近 0，機率尺度上只有 StyleGAN 看得出變化。
- wiki 和 FFHQ 同為真圖，結果不一定相同，組間差異不全是真假造成的。

### 9.9 附加檢查：判對與判錯的拆解

檢查 9.3、9.4 的差異是否只靠判錯的圖片撐起來。依原圖判斷（`pilot_youden` 門檻）與實際真假分成四格，只含灰階遮擋與 strong 平滑。

| 模型 | 真、判對 | 真、判錯 | 假、判對 | 假、判錯 |
|---|---|---|---|---|
| CNNDetection | 638 | 354 | 836 | 474 |
| SyntheticSight | 857 | 135 | 566 | 744 |
| UnivFD | 719 | 273 | 1,014 | 296 |

每個模型一張圖。第一欄是全部圖片，其餘四欄是拆解；橘點為臉部區域或皮膚，菱形為對照（隨機區塊或背景），右側數字是兩者的差（\* 表示 95% CI 含 0）。UnivFD、SyntheticSight 單位為分，CNNDetection 為 logit。完整數值與 CI 見 `correct_split_stats.csv`。

![CNNDetection：判對與判錯拆解](figures/occlusion_split_cnndetection.png)

![SyntheticSight：判對與判錯拆解](figures/occlusion_split_syntheticsight.png)

![UnivFD：判對與判錯拆解](figures/occlusion_split_univfd.png)

- **UnivFD**：除右半臉（假、判對那格接近 0）外，各項四格方向一致。
- **CNNDetection**（logit 尺度）：眼、嘴、鼻、額頭、左右半臉與皮膚 − 背景四格皆為正；臉頰在假、判錯那格接近 0。
- **SyntheticSight**：判對的真圖上差異很小。這一格和「假、判錯」那格，原圖分數本來就接近 0，部位與對照改完分數都幾乎不動。差值接近 0 代表這批圖片看不出差異，不代表這些部位沒有影響。
- 比方向，不比各格大小：能移動的幅度受原分數限制，判對的圖原分數靠近兩端。

### 9.10 附加檢查：配對差在各來源是否一致（探索性）

![各來源分組的配對差](figures/occlusion_by_group.png)

比較組合很多，只看效果量與 CI。組間差異也可能來自格式或解析度，不一定來自真假。

- **UnivFD**：眼、嘴、鼻、臉頰、額頭五組方向一致。例外是 StyleGAN 組的平滑：頻帶的差在 light、medium、strong 為 +2.1、+3.6、−3.2 分。
- **CNNDetection**：各組幾乎都是正值（例外為 text2img 的臉頰，接近 0），平滑差在各組隨強度增加。
- **SyntheticSight**：平滑差主要出現在 wiki、text2img、inpainting（strong 約 −4 到 −7 分），FFHQ、StyleGAN 接近 0。FFHQ 原圖分數中位數約 0.0005 分，分數上看不出變化，不等於沒有反應。

### 9.11 附加檢查：正臉敏感度

只用 `pose_ok_15` 的圖（遮擋約 1,510 張、平滑 1,416 張），主要配對的方向全部不變。變化較大的是 CNNDetection 臉頰（logit +0.66 → +0.30）。此檢查沒有直接確認臉頰遮罩是否蓋到眼鏡，且正臉子集的來源比例和全體不同。

## 10. 交叉核對

| 對象 | 版本 | 結果 |
|---|---|---|
| WEI `hsiang_cohort_2302_summary.csv` | `9dd095a` | 270 列：張數與翻轉數相同，其他數值差異在四捨五入位數 |
| DA `TCAV_TEST.md`（Test 配對影像平滑，CNNDetection） | `99417c8` | strong 的 logit 平均變化差距在 0.004 內，上升比例在 0.4 個百分點內；彙總層級比對，樣本差 1 張 |

DA 已用 CNNDetection 做過皮膚與背景的描述性比較，本實驗補上三模型、CI、檢定與強度對照。DA 的結論是平滑方向常推高 fake logit，但其置換對照不足以歸因於皮膚平滑；本實驗皮膚大於背景的結果可作補充，仍受下列紋理限制。DA 正式 test 只用 strong，light、medium 沒有可比的正式數字。

## 11. 限制

- **每種填法都會留下自己的痕跡**（色塊、模糊、拉伸紋路），沒有一種是中性的；大面積的 inpaint 尤其不自然。四種填法只能檢查結果是否穩定，不能排除遮擋本身的影響。
- 任意位置的隨機對照可能落在臉上、背景或頭髮上，落點比例未統計；臉內、臉外的對照只有眼、嘴、鼻、額頭有做。
- 眼、嘴的臉外對照，抽樣規則和其他對照略有不同：嘗試次數較少，也沒有排除和原部位重疊。
- 一次只遮一個部位，沒有測試多個部位同時遮住的情形。
- 背景與整塊皮膚的遮擋沒有對照（面積大，平移不出不重疊的位置）。
- 皮膚與背景原本的紋理不同，同一濾波實際磨掉的量也不同。
- ROI 失敗 54 張，其中 inpainting 50 張，有選擇偏誤。額頭與平滑的缺漏更多：inpainting 只有 407／499、wiki 457／499。依程式規則主要應為額頭可用面積不足，但結果檔未記錄逐張原因。
- 側臉的臉頰遮罩可能蓋到眼鏡等非皮膚處。
- 強度對照只適用平滑；遮擋的各填法沒有測不同參數。
- SyntheticSight 在部分擴散假圖上接近亂猜（ROC-AUC：text2img 0.48、inpainting 0.56），CNNDetection 在 text2img 也是（0.52，見 `docs/validation/performance/`）。這些組別的敏感度不代表模型靠該區域辨識假圖。
- 判對／判錯的分法取決於門檻。
- 原圖分數與 DA 的正式預測有小差異（每個模型與門檻最多 2 張判定不同）。執行裝置與 PyTorch 版本不同，成因未驗證。

## 12. 結果索引

表格在 `docs/validation/occlusion/`：

| 檔案 | 內容 |
|---|---|
| `valid_n.csv` | 各擾動的有效張數（配對張數在各比較表的 `n` 欄） |
| `delta_stats.csv` | delta 平均、中位數、CI（含 CNNDetection logit） |
| `flip_rates.csv` | 兩個門檻的雙向翻轉率 |
| `paired_stats.csv` | 全體配對差、CI、Wilcoxon、Holm，含四種填法與三種對照 |
| `group_paired_stats.csv`、`group_differences.csv` | 分組配對差，及假圖組減同來源真圖組 |
| `frontal_paired_stats.csv` | 正臉子集的配對差 |
| `correct_split_stats.csv` | 判對／判錯 × 真／假的配對差 |
| `magnitude_stats.csv` | 分數變動幅度（不分升降）的配對差，含四種填法與三種對照 |
| `fill_differences.csv` | 同一位置兩種填法的分數差 |
| `occluded_auc.csv` | 遮擋後的 ROC-AUC，與隨機位置比較 |
| `cross_check_wei.csv`、`cross_check_da.csv`、`cross_check_refs.json` | 交叉核對結果與對方版本 |
| `run_info.json` | 輸入、清單、姿勢檔的 SHA-256、種子、門檻、套件版本、程式 commit |

圖在 `docs/figures/`：`occlusion_delta_heatmap`、`occlusion_flip_rates_pilot_youden`、`occlusion_flip_rates_official`、`occlusion_split_cnndetection`、`occlusion_split_syntheticsight`、`occlusion_split_univfd`、`occlusion_smoothing_strength`、`occlusion_change_by_group`、`occlusion_by_group`、`occlusion_fill_change`、`occlusion_fill_magnitude`（皆為 `.png`）。

## 13. 重現分析

只需 CPU。兩個結果檔放在 `results/formal_occlusion_full/` 與 `results/formal_strength_merged/`。

```
python -m pip install -r requirements-analysis.txt
python -m experiments.occlusion.analyze
python -m experiments.occlusion.plots
git fetch && python -m experiments.occlusion.cross_check
```

產生表格的程式版本與輸入檔 SHA-256 見 `run_info.json`；清單 SHA-256 為 `24fedac17b7744076c4380f28be67a635c8475d9986c7ca504db0db3451f3443`。

## 14. 尚未完成

- **逐圖數值比對**：平滑是依 DA 的公式重新實作，只做過彙總層級比對（第 10 節）。
- **目視抽查**：只看過少量 pilot 樣本。
- 全組圖表、設定與限制的整合。
