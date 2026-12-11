# UnivFD 的 patch 與 CLS 平滑 TCAV

## 實驗設計

同一張 256×256 影像保留原圖，並分別做皮膚、配對背景和全圖平滑。皮膚 ROI 含雙頰與可見額頭，背景依既有程序配對編輯面積和羽化權重。三個區域都用同一種亮度頻帶衰減。原圖與強平滑圖用於訓練 CAV。強平滑使用 Gaussian σ 0.5 與 3.5、混合權重 1.0。留出圖另算輕、中度，使用 σ 0.5 與 2.5，權重分別為 0.35、0.65。UnivFD 沿用官方 224×224 中央裁切。區域對照先在 256×256 空間配對，裁切後保留的權重與位置另行量測。[既有區域與濾波實驗](TCAV_TEST.md#test-配對影像平滑)

沿用 CNNDetection 的 pilot 群組切分和同一批配對背景的候選訓練樣本。訓練與留出圖各自核對影像雜湊。三種強平滑在裁切後都有像素變化的圖才進入三區域比較。Logistic regression 沿用標準化特徵、L2 0.1 及不受懲罰的截距，使用 L-BFGS-B 求解相同的目標函式。CAV 定向為原圖朝強平滑圖，並正規化為單位向量。

實際納入 287 張訓練圖及 109 張留出圖，兩組均無裁切後缺少編輯的樣本。重建的 287 組皮膚／背景遮罩，面積與權重和既有配對紀錄一致。中央裁切後，兩區在訓練組與留出組保留的權重比例中位數皆為 100%。訓練背景的第 5 百分位為 98.4%。Pilot 的訓練和留出圖均和 formal test 核對樣本、人物、配對 ID 與 pHash（Hamming distance ≤ 4），未發現重疊。

UnivFD 提取 CLIP ViT-L/14 的 `resblocks.11` 和 `resblocks.17`。每個 block 各取 256 個 patch token 的平均與 CLS token，兩種表示分開訓練三條 CAV。正式測試共用一個 block，先比較 pilot 留出圖上六組 CAV 的嚴格遞增筆數總和（原圖 < 輕 < 中 < 強）。同分時比較強平滑投影高於原圖的總數，再同分則取較早的 block。[UnivFD 的 token 與梯度](UNIVFD_PHASE1.md#3-候選層與-vit-token-形狀交付-wei)

對正式 test 原圖的 fake logit 求方向導數。Patch CAV 平均加到 256 個 token，各加 `CAV / 16`，使完整擾動的 L2 長度為 1。CLS CAV 直接加在 CLS token 上。TCAV score 是正方向導數的比例，另報告平均導數和平均絕對導數。六組方向共用 30 次 pilot 群組重抽樣、999 次群組標籤置換，並以 199 條隨機單位方向提供對照。置換的 18 個檢定一起做 Holm 校正。重抽樣區間固定 test 圖片，反映 CAV 訓練樣本選擇的變異。

## Pilot 留出結果與層選擇

**正式比較使用 `resblocks.11`（第 12 個 block）**。六組各有 109 張留出圖，共 654 個投影序列。`.11` 有 651 個嚴格遞增，`.17` 有 639 個。兩層的六個方向都在 109／109 張上將強平滑投影排在原圖之上。

| 表示 | 平滑區域 | 原圖／強平滑分類準確率 | 四級投影嚴格遞增 |
| --- | --- | ---: | ---: |
| Patch | 皮膚 | 99.1% | 109／109 |
| Patch | 背景 | 92.2% | 107／109 |
| Patch | 全圖 | 100.0% | 109／109 |
| CLS | 皮膚 | 99.1% | 109／109 |
| CLS | 背景 | 92.7% | 108／109 |
| CLS | 全圖 | 100.0% | 109／109 |

用 UnivFD 重新推論相同的 109 張留出圖時，強皮膚、背景和全圖平滑的 fake logit 中位改變為 **+2.05、+1.60、+2.63**，升分張數為 **106、105、95**。三種強編輯用了同一濾波，但全圖處理的面積較大。這組數字量測實際改圖，下面的正式 TCAV 則量測原圖在特徵空間的局部方向導數。[逐圖編輯分數](../results/tcav_univfd/pilot_edited_scores.csv)

### CAV 分析圖

下圖顯示 109 張留出圖在原圖、輕、中、強平滑下的投影變化。每條細線是一張圖，粗線是中位數，各圖都以自身原圖投影歸零。不同子圖的縱軸範圍依數值調整。[逐圖資料](../results/tcav_univfd/pilot_projections.csv)

![UnivFD 留出圖 CAV 投影](../results/tcav_univfd/cav_analysis/heldout_projections.png)

下圖比較 30 次群組 bootstrap 的 CAV 與完整訓練資料 CAV 的 cosine，接近 1 表示重抽樣後方向相近。

![UnivFD CAV 重抽樣穩定性](../results/tcav_univfd/cav_analysis/bootstrap_stability.png)

下圖比較同一種表示內三條完整訓練 CAV 的方向 cosine。兩區域的編輯位置與紋理不同，且全圖編輯面積更大。

![UnivFD 不同區域 CAV 的方向相似度](../results/tcav_univfd/cav_analysis/cav_cosines.png)

### 皮膚 CAV 的 activation maximization

選用與 CNNDetection 相同的四張 pilot 留出人臉，從原圖出發，限制在臉頰與可見額頭的羽化遮罩內更新像素。圖由左至右為原圖、實際皮膚頻帶衰減、最大化與最小化 patch 皮膚 CAV 投影、最大化與最小化 CLS 皮膚 CAV 投影，以及最大化隨機 patch 方向。使用 `resblocks.11`、Adam 80 步、學習率 0.02，RGB 擾動限制在 ±0.08，加入 2 倍擾動均方與 4 倍相鄰差平方懲罰。五個方向一起計算，以平均投影作目標，保存為 PNG 後再量測。

| 來源 | 人臉 CAV 方向比較 |
| --- | --- |
| FFHQ | [查看](../results/tcav_univfd/cav_analysis/face_ffhq_033d2c7353_comparison.png) |
| Wiki | [查看](../results/tcav_univfd/cav_analysis/face_wiki_3de8587506_comparison.png) |
| StyleGAN | [查看](../results/tcav_univfd/cav_analysis/face_stylegan_0d5faeed5f_comparison.png) |
| text2img | [查看](../results/tcav_univfd/cav_analysis/face_text2img_0c741887d9_comparison.png) |

四張圖的 patch、CLS 正方向投影皆上升，反方向皆下降。Patch 正方向增加 2.50–3.32，CLS 正方向增加 5.87–11.23。視覺上皮膚區均出現細碎彩色紋理，隨機方向也有類似紋理。Patch 正方向在皮膚遮罩內的 Laplacian variance 為原圖的 5.63–247.18 倍。這些圖受到初始化、遮罩、正則化與像素限制影響，量測的是此設定下可提高投影的圖像變化。[逐圖數據](../results/tcav_univfd/cav_analysis/face_measurements.csv) · [執行設定](../results/tcav_univfd/cav_analysis/face_run.json)

### 從隨機雜訊出發

以三張不同種子的 224×224 RGB Gaussian 雜訊為初始化，分別最大化和最小化 patch、CLS 皮膚 CAV 投影，另有隨機 patch 方向。全圖像素都可更新，Adam 160 步、學習率 0.03，像素限制在 0–1，加入 0.1 倍偏離中灰的均方及 0.5 倍相鄰像素差平方懲罰。初始和最終投影都以 8-bit 圖片量測。

- [種子 42](../results/tcav_univfd/cav_analysis/noise_seed_42_comparison.png)
- [種子 123](../results/tcav_univfd/cav_analysis/noise_seed_123_comparison.png)
- [種子 2026](../results/tcav_univfd/cav_analysis/noise_seed_2026_comparison.png)

三組雜訊的 patch 正方向投影增加 29.44–31.34，CLS 正方向增加 64.98–69.41，反方向皆下降。這組設定在正、反及隨機方向下都產生細碎彩色紋理。[逐圖數據](../results/tcav_univfd/cav_analysis/noise_measurements.csv) · [執行設定](../results/tcav_univfd/cav_analysis/noise_run.json)

### Patch 投影位置

每個 patch 比較強平滑前後沿相應 CAV 的投影差。將平均編輯權重至少 0.2 的 patch 視為區內，權重為 0 的 patch 視為區外。在 109 張留出圖上，區內與區外的平均絕對投影差之比，中位數在皮膚為 **4.27 倍**、背景為 **5.05 倍**，兩組各有 109／109 張的比值大於 1。CLS 投影是每張圖一個值。全圖條件覆蓋整個裁切範圍。[逐圖定位統計](../results/tcav_univfd/spatial_projection.csv)

下圖每個來源各取一張留出圖。左側熱圖是編輯前後的投影差，綠框標記皮膚或背景實際覆蓋的 patch。右側是原圖中各 patch 沿相應 CAV 的 fake logit 方向導數。每組熱圖使用固定色階，紅色表示正值、藍色表示負值。

![UnivFD 留出圖的 patch 投影差與方向導數](../results/tcav_univfd/patch_maps.png)

## 正式 test 的 patch 與 CLS 比較

六條 CAV 都在同一批 2,302 張 test 原圖上評估。下表的三個校正 p 值依序對應 TCAV score、平均方向導數、平均絕對方向導數。

| 表示 | 平滑區域 | TCAV score | 平均方向導數 | 平均絕對導數 | Holm 校正 p 值 |
| --- | --- | ---: | ---: | ---: | --- |
| Patch | 皮膚 | 87.66% | +0.02684 | 0.02864 | 0.119／0.060／0.060 |
| Patch | 背景 | 83.93% | +0.02811 | 0.03056 | 0.119／**0.026**／**0.018** |
| Patch | 全圖 | 84.84% | +0.02123 | 0.02377 | 0.119／0.119／0.119 |
| CLS | 皮膚 | 90.36% | +0.30375 | 0.32096 | 0.088／0.055／**0.048** |
| CLS | 背景 | 87.97% | +0.33142 | 0.35494 | 0.119／**0.018**／**0.018** |
| CLS | 全圖 | 87.10% | +0.29817 | 0.32583 | 0.119／**0.018**／**0.018** |

皮膚在兩種表示的 TCAV score 都最高，六組正導數比例的置換檢定在校正後皆未達 0.05。**背景在 patch 和 CLS 的平均方向導數都最大，兩者都通過置換檢定。** CLS 全圖的平均方向導數也通過檢定，CLS 皮膚則只有平均絕對導數達顯著。這些 p 值比較各條 CAV 與各自的置換對照，三個區域之間的排序是描述性比較。六條 CAV 的重抽樣 cosine 中位數為 0.927–0.989。 [正式分組與重抽樣區間](../results/tcav_univfd/tcav_summary.csv) · [置換檢定與隨機方向對照](../results/tcav_univfd/tcav_permutation_tests.csv)

只看 499 張 Wiki 真人照，patch 的正導數比例依皮膚、背景、全圖為 78.4%、69.3%、81.4%，CLS 則為 79.0%、81.4%、81.8%。整體來看，**UnivFD 的 patch 表示能定位平滑編輯，對 fake logit 的敏感度則同時涉及皮膚、背景和全圖方向**。目前資料支持指定頻帶衰減可以提高分數，也顯示這種反應會出現在背景。皮膚專屬性仍缺乏證據。

### 數值核對

正式快取覆蓋全部 2,302 張，原圖 fake probability 與既有推論的最大差異是 1.79 × 10⁻⁷。六條方向各用一張真圖與一張假圖做中央有限差分，共 12 組皆通過。另逐圖驗證 109 張留出圖的 patch 投影差平均值可重建對應的圖像層級投影差。[有限差分](../results/tcav_univfd/finite_difference.csv) · [逐圖正式方向導數](../results/tcav_univfd/tcav_per_image.csv) · [執行紀錄](../results/tcav_univfd/formal_run.json)

## 重跑

從 `project/` 執行。需要已存在的 CNNDetection pilot 切分和背景配對索引、UnivFD 權重、皮膚分割與 face_alignment 權重。

```bash
.venv/bin/python -m experiments.features.tcav_univfd all
```

也可用 `masks`、`pilot`、`visuals`、`gradients`、`controls`、`score` 分段執行，`gradients` 可先獨立跑並續用已驗證的快取。預設輸出在 `results/tcav_univfd/`。

新增的方向視覺化可分別用 `.venv/bin/python -m experiments.features.tcav_univfd_cav_analysis face` 和 `.venv/bin/python -m experiments.features.tcav_univfd_cav_analysis noise` 重跑。人臉圖的原始執行使用完整 forward，後來為加快雜訊優化，將最佳化步驟改為計算到目標 block 為止，並核對其投影與完整 forward 相同。最終保存圖的投影和分數仍使用完整 forward 計算。投影與穩定性圖使用 `experiments/features/tcav_univfd_plots.py`，需要 matplotlib。原本 UnivFD CAV 是用 L-BFGS-B 擬合，既有結果沒有保存逐 epoch 的 loss，因此此報告保留留出投影和重抽樣穩定性分析圖。
