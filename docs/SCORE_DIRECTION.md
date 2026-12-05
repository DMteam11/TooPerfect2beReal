# CNNDetection 的 fake logit 敏感方向

從 10 張 pilot 留出人臉出發，直接對 CNNDetection fake logit 求輸入梯度。每個來源選兩張，涵蓋 FFHQ、Wiki、StyleGAN、text2img 和 inpainting。選樣使用既有 pilot 切分中符合 ROI 條件的前兩張，不以模型分數篩選。

每張人臉各產生五個版本。單步版本沿原始梯度的正、反方向更新，單步變化在固定 L2 長度的局部線性近似下最大化或最小化 logit。多步版本每一步重新計算梯度並投影回原圖附近的 L2 球，步數 24，單步 L2 長度為球半徑的六分之一。隨機版本使用同 L2 長度的高斯方向作對照。每張圖的 L2 球半徑為 `(8/255) × sqrt(像素通道數)`，等效 RGB RMS 為 8/255。每步把 RGB 裁切至 0–1。PNG 量化可能增加最多約 0.5/255 的 RMS 誤差。差異圖使用固定的 `128 + 8 × (編輯後 − 原圖)`，大變化會飽和。

| 來源 | 原圖與五個版本 | 放大 8 倍的 RGB 差異 |
|---|---|---|
| ffhq | [ffhq_033d2c7353](../results/score_direction/ffhq_033d2c7353_comparison.png) | [差異](../results/score_direction/ffhq_033d2c7353_differences.png) |
| ffhq | [ffhq_101c922d48](../results/score_direction/ffhq_101c922d48_comparison.png) | [差異](../results/score_direction/ffhq_101c922d48_differences.png) |
| wiki | [wiki_3de8587506](../results/score_direction/wiki_3de8587506_comparison.png) | [差異](../results/score_direction/wiki_3de8587506_differences.png) |
| wiki | [wiki_4011da7599](../results/score_direction/wiki_4011da7599_comparison.png) | [差異](../results/score_direction/wiki_4011da7599_differences.png) |
| stylegan | [stylegan_0d5faeed5f](../results/score_direction/stylegan_0d5faeed5f_comparison.png) | [差異](../results/score_direction/stylegan_0d5faeed5f_differences.png) |
| stylegan | [stylegan_14fb0a154a](../results/score_direction/stylegan_14fb0a154a_comparison.png) | [差異](../results/score_direction/stylegan_14fb0a154a_differences.png) |
| text2img | [text2img_0c741887d9](../results/score_direction/text2img_0c741887d9_comparison.png) | [差異](../results/score_direction/text2img_0c741887d9_differences.png) |
| text2img | [text2img_14fa44d621](../results/score_direction/text2img_14fa44d621_comparison.png) | [差異](../results/score_direction/text2img_14fa44d621_differences.png) |
| inpainting | [inpainting_16316951b4](../results/score_direction/inpainting_16316951b4_comparison.png) | [差異](../results/score_direction/inpainting_16316951b4_differences.png) |
| inpainting | [inpainting_283cd963c7](../results/score_direction/inpainting_283cd963c7_comparison.png) | [差異](../results/score_direction/inpainting_283cd963c7_differences.png) |

## 結果

10 張圖的單步梯度正方向均提高 fake logit，中位數增加 40.53，反方向均降低，中位數下降 34.07。多步正、反方向的 logit 變化中位數分別為 +411.94 與 −422.78。隨機方向的中位變化為 −6.87，範圍為 −14.61 至 +1.39。數據反映在指定擾動預算及搜尋步數下的模型反應，並列中位數用於描述這 10 張示範圖。

變化在比較圖及差異圖上主要呈細碎彩色紋理，放大差異可看見高頻圖案。以每個區域的像素差平方和占全圖差平方和的比例計算，10 張圖的單步正向變化中位數有 7.2% 落在皮膚、8.3% 落在其他臉部、84.5% 落在背景。多步正向的對應中位數為 16.9%、14.8%、67.5%。各區面積不同，這些比例受區域面積與遮罩定義影響，表示能量分布，無法單獨證明模型偏好背景。背景使用既有臉部輪廓與額頭估計區之外的範圍。

## 從隨機雜訊優化 fake logit

以三張互相獨立的高斯 RGB 雜訊為初始化，平均 0.5、標準差 0.1，裁切後量化為 8-bit。每張雜訊分別最大化及最小化 fake logit，Adam 學習率 0.02、100 步，並對偏離中灰的平方差和相鄰像素差平方加上 0.1、0.5 懲罰，整張圖片的 RGB 每步裁切至 0–1。沒有臉部遮罩及 CAV 投影目標。

| Seed | 比較圖 | 原始 fake logit | 最大化後 | 最小化後 |
|---|---|---:|---:|---:|
| 42 | [查看](../results/score_direction/noise_42_comparison.png) | −9.97 | +588.47 | −904.18 |
| 123 | [查看](../results/score_direction/noise_123_comparison.png) | −9.86 | +599.11 | −923.77 |
| 2026 | [查看](../results/score_direction/noise_2026_comparison.png) | −10.63 | +604.29 | −843.49 |

兩個方向均產生彩色、細碎的紋理。雜訊輸入位於自然人臉分布之外，這些圖反映了該優化條件下能改變模型分數的輸入模式。結果受正則化、種子與像素限制影響。

所有數字均以原圖或保存的 8-bit PNG 重算。大幅 logit 會使 sigmoid 機率接近 0 或 1，因此同時保留 logit 供比較。[人臉逐圖結果](../results/score_direction/faces.csv) · [雜訊結果](../results/score_direction/noise.csv) · [執行設定](../results/score_direction/run_info.json)

從 project 目錄重跑，臉部定位權重需位於 TORCH_HOME 指定的快取或 PyTorch 既有快取。

```bash
TORCH_HOME=/private/tmp/tp2r-torch .venv/bin/python -m experiments.features.score_direction
```
