# 140k 重疊查核與正式測試清單

[正式清單](../../../data/test_manifest.csv) 保留 2,302 張（992 真、1,310 假）。三個模型共用這份清單，切分維持 `test`。原有影像路徑與 `sample_id` 沿用第一階段版本。

## 排除依據

| 首要原因 | 排除張數 |
|---|---:|
| 已確認跨切分近似影像 | 59 |
| 影像相似度至少 0.80，且有部分局部幾何證據 | 137 |
| 已排除 Wiki 原圖的同一 DFF 三元組成員 | 2 |
| 合計 | 198 |

兩張三元組成員為 `text2img_ad6bfe0822` 和 `inpainting_d6bff44bee`。它們跟著 Wiki 原圖 `wiki_2d914da987` 一起排除，保留其餘 DFF 三元組的完整性。Text2img 的三元組關係用於抽樣與評估。

[逐張決策](decisions.csv) 記錄原來 2,500 張的 `primary_keep`、排除原因與參考檔名。[配對證據](near_copy_findings.csv) 收錄正式清單的幾何確認與待複核影像配對。部分幾何證據的排除是保守選擇，這些配對在證據表仍標為 `review`。較弱影像候選及僅具身分相似線索的樣本，依決策表留在主評估。

## 查核範圍

- 對照 140k 官方 train 100,000 張和 validation 20,000 張。全數正式測試影像皆無完全相同的檔案或解碼 RGB。近似影像先以 SSCD 檢索每個參考切分的前 10 筆，再核對第一名及相似度至少 0.49 的候選。幾何確認使用 SIFT 對應、RANSAC、配準後梯度與灰階相關性。60 張參考圖的四類變形共 240 個版本均找回原圖並通過幾何檢查。變形涵蓋 JPEG 品質 45、中央保留 75% 的裁切、角落保留 65% 的裁切，以及翻轉加 JPEG。
- 身分線索來自第三方 ID-FFHQ 標籤及 FaceNet 相似度。正式的 500 張 FFHQ 中有 180 張具第三方標籤。這些線索的涵蓋範圍有限。更大幅的變形、其餘人的同身分重疊，以及 UnivFD 的 CLIP 預訓練資料重疊仍無法完整核實。

方法與標註來源。[SSCD](https://github.com/facebookresearch/sscd-copy-detection) · [FaceNet 實作](https://github.com/timesler/facenet-pytorch) · [ID-FFHQ](https://huggingface.co/datasets/uglasses/ID-FFHQ)

## 重現正式評估

[執行紀錄](run_info.json) 列出原始清單的 Git commit、新舊清單 SHA-256、掃描設定及權重雜湊。從原始 commit 取出同一份 `data/test_manifest.csv`，用 `sample_id` 對接 `decisions.csv`，依原順序保留 `primary_keep=1` 的 2,302 列。雜湊以 Git blob 位元組為準。正式評估可用相同的 ID 集合篩三個模型的[既有分數](../../../docs/validation/formal_results/README.md)，沿用固定權重、前處理與門檻。
