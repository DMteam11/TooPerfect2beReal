# CNNDetection 皮膚平滑 TCAV 正式測試

## 實驗設計

在定版 `data/test_manifest.csv` 的 2,302 張原始 test 輸入上計分，包含 992 張真圖、1,310 張假圖。沿用 pilot 凍結的 18 條 CAV，涵蓋 layer1–3、真圖／假圖／混合，以及雙邊濾波／頻帶衰減。報告重點是 layer2 的混合來源 CAV，涵蓋頻帶衰減主要候選與雙邊濾波比較。相同概念集的 layer1、layer3 提供跨層比較。程式比對定版 manifest、模型權重與 CAV 的雜湊，並檢查 pilot 訓練與 test 之間的樣本 ID、人物鍵、配對 ID 與 pHash Hamming distance ≤ 4 的近重複。全部 test 影像都納入。

正式 test 評估前凍結的主候選是 `layer3/mixed/frequency`。完成 test 分析後，根據 pilot 方向穩定性及 test 上 CAV 重抽樣結果，將報告重點改為 layer2。這是看過 test 結果後的分析決定。原始 CAV index、程式產生的 `primary_candidate` 欄位和 run info 保留當時指定的 layer3，供追溯；本報告的 layer2 結果屬於事後重點分析。

逐圖敏感度 `s_i` 是 CNNDetection 的 **fake logit** 沿 CAV 的方向導數。CAV 的正方向指向更平滑的皮膚。在 layer 輸出以 `v / sqrt(H × W)` 均勻鋪到各空間位置，使完整擾動的 L2 長度為 1。皮膚 ROI 用於 pilot 概念影像製作，test 評估量測此特徵空間方向的局部反應。[Pilot CAV 設定](TCAV_FIXED_LR18.md) · [TCAV 原論文](https://proceedings.mlr.press/v80/kim18d.html)

| 指標 | 計算方式 |
|---|---|
| TCAV score | `s_i > 0` 的樣本比例。 |
| Mean sensitivity | `mean(s_i)`，保留方向。 |
| Absolute sensitivity | `mean(abs(s_i))`，保留反應幅度。 |

每條皮膚 CAV 在同一批 test 影像另計算 30 條 pilot 群組 bootstrap CAV，報告分數的 2.5 與 97.5 百分位。區間反映 pilot 重抽樣對 CAV 的影響，test 樣本固定。

混合頻帶的三層及 layer2 的混合雙邊組各重訓 199 條標籤置換 CAV。每次以 pilot 訓練群組為單位交換原圖／磨皮標籤，共用交換清單。以全體 test 的 TCAV score 離 0.5、mean sensitivity 離 0 的距離計算雙尾 p 值。Absolute sensitivity 使用上尾 p 值。頻帶衰減的九個檢定與後續雙邊濾波的三個探索性檢定分別採 Holm 校正。

背景對照在同一張 pilot 影像上，把相同強度的濾波施於臉部輪廓、可見臉部皮膚及額頭估計區以外的背景候選區。匹配每張皮膚編輯的非零混合權重個數及權重分布，再以同一組 LR 設定重訓。雙邊濾波沿用 pilot 高強度設定（直徑 17、色彩 sigma 0.09、空間 sigma 5）。兩種區域的形狀與原始紋理可不同，背景對照供描述性比較。

Random CAV 對照在每層的通道空間獨立抽 199 條標準高斯向量，再逐條正規化為 L2 單位向量。三層維度為 256、512、1,024，seed 為 20261206。直接套用與訓練 CAV 相同的空間鋪法和 test 梯度，每條方向都計算三項指標。這項對照衡量任意特徵方向的反應。標籤置換則保留 pilot 影像配對和 LR 訓練流程。

## 正式 test 結果

下表為混合來源、頻帶衰減的凍結 CAV。完整 18 組結果及分組資料見彙總表。

| 層 | TCAV score | Mean sensitivity | Absolute sensitivity | TCAV score 的 pilot bootstrap 95% 區間 |
|---|---:|---:|---:|---:|
| layer1 | 84.32% | +0.05149 | 0.06067 | 76.96%–88.21% |
| layer2（報告主要分析候選） | 94.87% | +0.23387 | 0.24079 | 87.54%–99.63% |
| layer3（原先凍結主候選） | 44.35% | −0.00492 | 0.02886 | 0.03%–100.00% |

Layer2 的六條凍結 CAV 在全體 test 均呈正向平均反應，TCAV score 為 88.49%–98.52%。Layer3 的六條則跨 13.73%–90.66%。原先的 layer3 候選平均反應接近零，且 bootstrap 區間幾乎涵蓋整個 TCAV score 範圍。

### Layer2 的兩種濾波

Pilot 的混合雙邊與混合頻帶 CAV 的 bootstrap cosine 中位數分別為 0.908、0.909，兩條 CAV 彼此的 cosine 為 0.929。兩種濾波都支持 layer2 作為方向較穩定的分析重點。[Pilot CAV 比較](TCAV_FIXED_LR18.md)

| 凍結皮膚 CAV | TCAV score | Mean sensitivity | Absolute sensitivity | TCAV score 的 pilot bootstrap 95% 區間 |
|---|---:|---:|---:|---:|
| 頻帶衰減 | 94.87% | +0.23387 | 0.24079 | 87.54%–99.63% |
| 雙邊濾波 | 88.49% | +0.14995 | 0.16395 | 69.61%–98.97% |

雙邊濾波的皮膚 CAV 在真圖與假圖上分別得到 88.00%、88.85% 的 TCAV score。兩種濾波的皮膚 CAV 均經常推高 fake logit，雙邊濾波的反應幅度較小，且 CAV 重抽樣後的分數範圍較寬。

### Layer2 頻帶衰減候選分組

| Test 分組 | N | TCAV score | Mean sensitivity | Absolute sensitivity |
|---|---:|---:|---:|---:|
| 真圖 | 992 | 95.16% | +0.24596 | 0.25179 |
| 假圖 | 1,310 | 94.66% | +0.22471 | 0.23246 |
| FFHQ | 493 | 97.36% | +0.26695 | 0.26911 |
| Wiki | 499 | 92.99% | +0.22522 | 0.23467 |
| StyleGAN | 312 | 97.44% | +0.24004 | 0.24190 |
| text2img | 499 | 94.39% | +0.23235 | 0.24159 |
| Inpainting | 499 | 93.19% | +0.20749 | 0.21741 |

### Layer3 原先候選分組

| Test 分組 | N | TCAV score | Mean sensitivity | Absolute sensitivity |
|---|---:|---:|---:|---:|
| 真圖 | 992 | 40.32% | −0.00863 | 0.02938 |
| 假圖 | 1,310 | 47.40% | −0.00212 | 0.02846 |
| FFHQ | 493 | 38.74% | −0.01050 | 0.03005 |
| Wiki | 499 | 41.88% | −0.00677 | 0.02872 |
| StyleGAN | 312 | 75.32% | +0.02187 | 0.03161 |
| text2img | 499 | 22.44% | −0.02085 | 0.02998 |
| Inpainting | 499 | 54.91% | +0.00163 | 0.02497 |

### 置換與背景對照

三層、三指標的九個置換檢定均未達 Holm 校正後的 0.05 門檻，最小校正後 p 值為 0.72。Layer2 在置換 CAV 下的 TCAV score 95% 分位範圍是 0.09%–100.00%。它的 94.87% 反映凍結方向在 test 上經常推高 fake logit，但現有對照未支持把反應歸因於皮膚平滑。

背景配對保留 287／288 張 pilot 訓練圖。一張 Wiki 影像的候選區小於所需編輯面積，成對比較的兩條 CAV 均使用同一批 287 張。兩條 CAV 仍在完整 2,302 張 test 上評估。

| 層 | 皮膚／背景 TCAV score | 皮膚／背景 Mean sensitivity | 皮膚／背景 Absolute sensitivity |
|---|---:|---:|---:|
| layer1 | 84.27%／66.64% | +0.05152／+0.01317 | 0.06065／0.03423 |
| layer2 | 95.09%／94.05% | +0.24202／+0.32607 | 0.24868／0.34436 |
| layer3 | 54.95%／56.34% | +0.00569／+0.01269 | 0.02871／0.05815 |

Layer3 在取掉同一張 Wiki 訓練圖後，皮膚 CAV 的 TCAV score 由 44.35% 變為 54.95%，與 bootstrap 顯示的方向敏感性一致。

Layer2 雙邊濾波的背景對照使用相同的 287 張 pilot 配對，並與頻帶衰減一樣在全部 2,302 張 test 圖上計分。

| Layer2 配對比較 | 皮膚／背景 TCAV score | 皮膚／背景 Mean sensitivity | 皮膚／背景 Absolute sensitivity |
|---|---:|---:|---:|
| 頻帶衰減 | 95.09%／94.05% | +0.24202／+0.32607 | 0.24868／0.34436 |
| 雙邊濾波 | 89.40%／94.57% | +0.15721／+0.34221 | 0.17035／0.35726 |

兩種濾波都顯示，正方向導數占比高的現象也出現在背景。背景 CAV 在兩種濾波下的平均反應幅度都較大，雙邊濾波的背景 TCAV score 也高於皮膚。相近的高分可以出現在相似度較低的方向上，頻帶衰減與雙邊濾波兩組的配對皮膚／背景 CAV cosine 分別是 0.135、0.189。

雙邊濾波的凍結皮膚 CAV 在置換對照下，TCAV score、mean sensitivity 與 absolute sensitivity 的未校正 p 值依序為 0.485、0.365、0.340，Holm 校正後均為 1.000。這些檢定比較皮膚 CAV 與置換 CAV，皮膚與背景的差異見上表的描述性比較。

### Random CAV 對照

下表列出完整 test 的 Random CAV 中位數及第 2.5–97.5 百分位。百分位反映 199 條隨機方向的分布，test 樣本固定。

| 層 | TCAV score | Mean sensitivity | Absolute sensitivity |
|---|---:|---:|---:|
| layer1 | 51.74%（7.70%–89.89%） | +0.00123（−0.05654 至 +0.05089） | 0.03989（0.02913–0.06595） |
| layer2 | 41.01%（0.00%–99.87%） | −0.01705（−0.35924 至 +0.31026） | 0.13346（0.06781–0.39251） |
| layer3 | 46.61%（0.00%–100.00%） | −0.00285（−0.50197 至 +0.70501） | 0.18786（0.04509–0.73707） |

Layer2 凍結混合皮膚 CAV 在兩種濾波下的三項指標均在同層隨機方向的中央 95% 範圍內。

Layer3 原先候選的 absolute sensitivity 為 0.02886，低於同層 Random CAV 的第 2.5 百分位 0.04509。這支持 fake logit 沿該皮膚 CAV 的局部反應偏弱。Layer3 對其他方向仍可有較大反應，隨機方向的 absolute sensitivity 中位數為 0.18786。

## 完成範圍與尚待回答的問題

本輪已完成三層、18 條凍結皮膚 CAV 在正式 test 的三項指標，並完成 CAV 重抽樣、標籤置換、隨機方向，以及 layer2 兩種濾波的背景對照。結果可作為本輪探索性分析的交付。

- **皮膚專一性**。背景平滑方向也經常推高 fake logit，因此「常推高」這個現象可見於兩種區域。TCAV score 只計算正導數的比例，兩個高分無法判定兩種區域的效應等效。背景和皮膚的紋理、區域形狀與位置也不同。
- **實際影像改變**。下方配對影像實驗量測兩種指定濾波及區域的實際效果。
- **不同平滑方式和影像來源的泛化**：現有概念由兩種人工處理建立，結果對其他強度、方法與自然皮膚紋理的適用性仍待驗證。
- **選擇與不確定性**：layer2 作為報告重點是在觀察 test 後決定，test 分組及比較屬於探索性結果。CAV bootstrap 固定 test 影像，未量化 test 人物或來源抽樣的不確定性。新的獨立評估資料可檢查結論能否重現。
- **概念方向的穩定性**：layer2 的 bootstrap 較穩定，但分類原圖與磨皮圖可能利用與皮膚平滑一同改變的訊號。layer3 對訓練樣本的敏感性也使其單一 CAV 的結果難以概括。

## Test 配對影像平滑

使用前述兩種高強度濾波與相同皮膚 ROI，背景使用相同非零面積及混合權重分布。每張圖在原圖基礎上分別產生皮膚與背景兩個版本。2,302 張中 2,110 張完成四種條件，其中 921 真圖、1,189 假圖。其餘 137 張皮膚或額頭不足、53 張定位超出邊界、2 張未偵測到臉。各結果共用同一批成功樣本。

Laplacian variance 使用各編輯遮罩權重大於 0.9 的區域，侵蝕一個像素後，在同一固定區域上比較前後灰階 Laplacian variance。其與既有整個臉頰及額頭加權的 `skin_smoothness` 定義不同。變化量是編輯後減原圖。

| 濾波 | 區域 | variance 下降比例 | variance 編輯後／原始中位數 | logit 上升比例 | logit 平均變化 | fake probability 平均變化 |
|---|---|---:|---:|---:|---:|---:|
| 頻帶衰減 | 皮膚 | 99.95% | 0.206 | 95.73% | +3.079 | +0.0114 |
| 頻帶衰減 | 背景 | 99.62% | 0.156 | 78.01% | +1.845 | +0.0045 |
| 雙邊濾波 | 皮膚 | 99.24% | 0.183 | 95.36% | +2.718 | +0.0103 |
| 雙邊濾波 | 背景 | 77.68% | 0.630 | 82.37% | +1.848 | +0.0067 |

以同一張圖的皮膚 logit 變化減去背景變化，頻帶衰減的平均差為 +1.233、雙邊濾波為 +0.870，分別有 67.49%、64.45% 的影像皮膚變化較大。這些是對應編輯的描述性結果，背景與皮膚原本的紋理及實際平滑幅度不同。兩種皮膚平滑的 logit 正向比例與 layer2 皮膚 CAV 的正向反應方向一致，兩者的數值尺度及擾動方式不同。

既有 test 特徵表按 sample ID 與 CNNDetection 原圖 fake probability 對齊後，皮膚 Laplacian variance（`skin_smoothness`）與 fake probability 的 Spearman 相關，全體 2,247 張為 −0.318，真圖 989 張為 −0.353，假圖 1,258 張為 −0.239。這是本次對既有結果新增的相關計算，反映原圖之間的排序關係。較低 variance 代表該指標下紋理較平滑，相關性本身不代表因果。

重跑使用 `TORCH_HOME=/private/tmp/tp2r-torch .venv/bin/python -m experiments.features.tcav_intervention`，再執行 `.venv/bin/python -m experiments.features.tcav_intervention_report`。執行會記錄每個樣本和失敗原因，並檢查輸入雜湊。 [逐圖結果](../results/tcav_intervention/per_image.csv) · [分組摘要](../results/tcav_intervention/summary.csv) · [成對差值](../results/tcav_intervention/paired.csv) · [樣本統計](../results/tcav_intervention/summary_info.json)

### 數值驗證

抽查一張真圖、一張假圖的三層方向導數，六組中央有限差分均通過。按 ID 對齊本次 2,302 張影像與既有 CNNDetection 推論，fake probability 最大絕對差為 6.27 × 10⁻⁸。抽查樣本逐張與分批執行的梯度一致。

本次配對平滑的 2,110 張原圖與既有 CNNDetection 分數按 ID 比較，fake probability 最大絕對差同為 6.27 × 10⁻⁸。

## 重跑與輸出

從 `project/` 執行。完整流程需要本機影像、CNNDetection 權重、共用臉部 ROI 模型，以及 [pilot 固定 CAV 與 activation cache](TCAV_FIXED_LR18.md#重跑與結果)。

```bash
.venv/bin/python -m experiments.features.tcav_test
```

已有對應的中間檔時，可用 `tcav_test gradients`、`tcav_test_controls permuted`、`tcav_test_controls background`、`tcav_test score` 分段重跑。模組都位於 `experiments.features`。本次梯度以 CPU、4 threads、batch size 8 執行，兩個 pilot 對照以 CPU、2 threads 執行。對照的標籤置換 seed 為 20261205。

已有梯度與頻帶衰減對照時，可單獨重跑雙邊濾波的 layer2 對照與彙總。

```bash
.venv/bin/python -m experiments.features.tcav_test_controls permuted --filter bilateral
.venv/bin/python -m experiments.features.tcav_test_controls background --filter bilateral
.venv/bin/python -m experiments.features.tcav_test score
```

- [逐圖方向導數](../results/tcav_test/sensitivities.csv)保留 `sample_id`、真假、來源、子來源、fake logit、方向導數及其絕對值。
- [彙總](../results/tcav_test/summary.csv)保留全體、真假、來源及子來源的三項指標與 pilot CAV 重抽樣區間。
- [各條重抽樣 CAV 結果](../results/tcav_test/cav_bootstrap_metrics.csv)、[置換分布](../results/tcav_test/permutation_metrics.csv)和[置換檢定](../results/tcav_test/permutation_tests.csv)保留重跑抽樣結果與校正後 p 值。
- [Random CAV 向量](../results/tcav_test/random_cavs.npz)、[逐條指標](../results/tcav_test/random_cav_metrics.csv)和[分組百分位](../results/tcav_test/random_cav_summary.csv)由 `tcav_test score` 產生。
- [背景配對紀錄](../results/tcav_test/background_pilot_matches.csv)、[梯度驗證](../results/tcav_test/gradient_check.json)和[執行紀錄](../results/tcav_test/run_info.json)保留控制條件、數值檢查與輸入雜湊。
- [雙邊濾波背景配對紀錄](../results/tcav_test/bilateral/background_pilot_matches.csv)保留 layer2 補充實驗的實際配對及編輯像素數。

## 全圖模糊補充實驗

每張 256×256 test 原圖各自產生三個 RGB Gaussian 模糊版本（σ 為 0.75、1.5、3.0 像素，使用反射邊界）和一個全圖亮度頻帶衰減版本（沿用 `strong` 的 σ 0.5 與 3.5，混合權重 1.0）。從 pilot 留出集的五個來源各抽查三張，15 張的 Laplacian variance 都隨 Gaussian 強度遞減。正式分析沿用這組強度。所有版本經相同模型前處理，逐圖記錄編輯後減原圖的 fake logit 和全圖 Laplacian variance。

全圖條件納入定版 2,302 張。與既有皮膚／背景頻帶衰減並排比較時，按 `sample_id` 限於三個區域均有分數的 2,110 張。舊的局部結果使用同面積背景對照。全圖套用相同濾波設定時改動較多像素，區域比較反映這三種實際操作的效果。

| 全圖操作 | 全體 logit 中位變化 | 全體上升比例 | Wiki 真人 logit 中位變化 | Wiki 真人上升比例 |
|---|---:|---:|---:|---:|
| Gaussian σ 0.75 | +1.25 | 68.1% | +0.47 | 56.7% |
| Gaussian σ 1.5 | +2.61 | 71.2% | +1.66 | 63.3% |
| Gaussian σ 3.0 | +6.90 | 85.2% | +6.55 | 85.0% |
| 強頻帶衰減 | +9.55 | 93.7% | +8.72 | 91.4% |

Wiki 真人組有 499 張。三種 Gaussian 強度的 logit 中位變化依序上升，強模糊的平均 fake probability 變化為 +0.78 個百分點。反應在不同來源間有差異，inpainting 在前兩級 Gaussian 的 logit 中位變化皆約 −0.07。2,110 張配對子集使用同一種頻帶衰減時，全圖、皮膚、背景的 logit 中位變化分別為 +9.67、+2.95、+1.64。 [配對反應圖](../results/tcav_global_blur/blur_response.png)

另以 `layer2` 的空間平均 activation 訓練兩條全圖 CAV，分別使用中度 Gaussian（σ 1.5）和 `strong` 頻帶衰減。沿用既有群組切分與固定 logistic regression 設定，兩條 CAV 都使用和皮膚／背景頻帶對照相同的 287 張 pilot 訓練圖，另在 109 張 pilot 留出圖檢查三種強度的投影順序。正式 TCAV 使用同一批 2,302 張原圖的既有快取梯度，保留 30 次群組重抽樣、199 次成組標籤置換和既有隨機方向。六個置換檢定以 Holm 校正。正式測試的輸入影像依快取梯度的雜湊核對。

| Layer2 CAV | TCAV score | Mean sensitivity | Absolute sensitivity | 三項 Holm 校正 p 值（同欄序） |
|---|---:|---:|---:|---|
| 全圖 Gaussian 模糊 | 0.17% | −0.496 | 0.496 | 0.130、0.040、0.040 |
| 全圖頻帶衰減 | 100.00% | +0.693 | 0.693 | 0.130、0.030、0.030 |
| 皮膚頻帶衰減（配對對照） | 95.09% | +0.242 | 0.249 | 見前述對照 |
| 背景頻帶衰減（配對對照） | 94.05% | +0.326 | 0.344 | 見前述對照 |

兩條全圖 CAV 的留出分類準確率均為 100%，各自在同濾波方式的 109 張留出圖上呈現嚴格遞增的投影。Gaussian CAV 的正方向在特徵空間中幾乎都使 logit 下降，但實際 Gaussian 像素編輯大多使 logit 上升。頻帶衰減下兩種量測的方向則一致。實際改圖可同時改變多個 activation 方向，這組結果顯示對模糊的反應會隨所用的濾波和量測方式而異。兩條 CAV 的平均敏感度與平均絕對敏感度通過置換檢定，正導數比例的檢定未達顯著。兩條 CAV 各在一張真圖和一張假圖通過中央有限差分核對。 [方向導數核對](../results/tcav_global_blur/gradient_check.json)

從 `project/` 重跑。

```bash
.venv/bin/python -m experiments.features.tcav_global_blur all --threads 8 --batch-size 8
```

[配對摘要](../results/tcav_global_blur/paired_summary.csv) · [同圖區域比較](../results/tcav_global_blur/frequency_matched.csv) · [TCAV 摘要](../results/tcav_global_blur/tcav_summary.csv) · [置換檢定](../results/tcav_global_blur/tcav_permutation_tests.csv) · [留出圖投影](../results/tcav_global_blur/pilot_projections.csv)
