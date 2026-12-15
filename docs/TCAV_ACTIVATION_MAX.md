# Layer2 皮膚平滑 CAV 的 activation maximization

從 pilot 留出集中各選一張 FFHQ、Wiki、StyleGAN、text2img 影像，使用 CNNDetection 的 layer2 空間平均 activation，分別沿混合頻帶與混合雙邊 CAV 最大化投影。額外做頻帶反方向與一條隨機單位方向對照。顯示原圖以及兩種實際高強度平滑版本。選樣依已保存切分的順序，屬於四張示範圖。

| 來源 | 比較圖 |
|---|---|
| FFHQ | [查看](../results/tcav_activation_max/ffhq_033d2c7353_comparison.png) |
| Wiki | [查看](../results/tcav_activation_max/wiki_3de8587506_comparison.png) |
| StyleGAN | [查看](../results/tcav_activation_max/stylegan_0d5faeed5f_comparison.png) |
| text2img | [查看](../results/tcav_activation_max/text2img_0c741887d9_comparison.png) |

每張比較圖依序為原圖、頻帶濾波、雙邊濾波、頻帶 CAV 正方向、頻帶 CAV 反方向、雙邊 CAV 正方向、隨機方向。兩種濾波是直接編輯，其他結果透過輸入梯度優化。

四張圖的兩個 CAV 正方向投影都增加，頻帶反方向投影都減少。CAV 正方向產生彩色高頻紋理，隨機方向也呈現類似紋理。四張圖的頻帶正方向高權重皮膚區 Laplacian variance 是原圖的 6.36、205.59、55.04、26.45 倍。該例的投影增加並沒有呈現視覺上的磨皮。最大化可以找到提高概念投影的局部輸入擾動，輸出也受到初始化、空間遮罩、像素限制、正則化和優化方法影響，這四張圖無法單獨說明 CAV 的完整語義。

優化從原圖出發，使用原圖偵測的雙頰與額頭皮膚 ROI 及 6 像素羽化。每通道像素擾動限制在 ±0.08（RGB 0–1），遮罩外保持原值。Adam 學習率 0.02，80 步，對擾動加平方 L2 和鄰接差平方懲罰，係數分別為 2 和 4。沒有對 fake logit 做最佳化。Laplacian variance 固定量測權重大於 0.9 的皮膚遮罩，並先侵蝕一個像素。優化結果先量化成 PNG 再計算數據。

[逐圖數值](../results/tcav_activation_max/measurements.csv) · [執行與輸入紀錄](../results/tcav_activation_max/run_info.json)

從 project 目錄重跑：

```bash
TORCH_HOME=/private/tmp/tp2r-torch .venv/bin/python -m experiments.features.tcav_activation_max
```

## 從隨機雜訊開始

從三張獨立的 256×256 RGB 高斯雜訊開始，每個 channel 以 0.5 為均值、0.1 為標準差，裁切至 0–1。全圖 pixels 可更新，Adam 學習率 0.03，共 160 步，每步裁切至 0–1。目標最大化 layer2 空間平均 activation 沿單位 CAV 的投影，另以影像對 0.5 的均方差及相鄰像素差平方加上 0.1、0.5 的懲罰。沒有臉部遮罩，也沒有優化 fake logit。種子 42、123、2026 使用同一組初始影像分別比較頻帶正方向、頻帶反方向、雙邊正方向與一條隨機單位方向。

- [種子 42](../results/tcav_activation_noise/seed_42_comparison.png)
- [種子 123](../results/tcav_activation_noise/seed_123_comparison.png)
- [種子 2026](../results/tcav_activation_noise/seed_2026_comparison.png)

三個初始化下，頻帶正方向投影增加約 1.282–1.287，頻帶反方向減少約 1.004–1.019，雙邊正方向增加約 1.127–1.142。三種正方向都生成重複的高頻圖紋，頻帶與雙邊結果視覺上相似，隨機方向也產生明顯紋理。結果反映所選的 CAV、雜訊初始化、正則化和最佳化設定。僅憑此圖不能確認人臉上的皮膚平滑概念外觀。

初始投影以未量化的雜訊計算，最終投影與 fake logit 由保存的 8-bit 圖像計算。完整數據和 seed 記錄見[逐張數值](../results/tcav_activation_noise/measurements.csv)與[執行紀錄](../results/tcav_activation_noise/run_info.json)。重跑指令為 `.venv/bin/python -m experiments.features.tcav_activation_noise`。
