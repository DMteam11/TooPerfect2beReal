# 三模型正式測試結果

本目錄提供三模型在 `data/test_manifest.csv` 的逐圖分數與兩組分類結果。測試清單 SHA-256 為 `3d55a9c41e66b9c26976cafd39484ca2a512effecdb8055da11767a67fd03867`，每模型 2,500 筆。清單中的影像需另從小組共用位置取得。

各模型原名稱目錄使用官方門檻，`_pilot_youden` 目錄使用 600 張 pilot 選出的 Youden 門檻。兩組的 `score_fake` 相同，後者由前者逐圖分數重新分類。每組包含 `predictions.csv`、`summary.json` 和 `run_info.json`，以 `sample_id` 對接清單和其他結果。`path` 已轉為專案根目錄相對路徑。

`pilot_thresholds_youden.json` 保留完整門檻和 pilot 分析資訊，其中 `source_predictions` 指 DA 當時本機的 pilot 輸出路徑。SyntheticSight 的 140k pilot 使用上游曾用來選模型及門檻的 validation 資料。正式 test 的分數未用於選擇這組門檻。

三模型的推論與梯度介面基於 commit `7463396`，在 ARM64 CPU 執行，權重和前處理記錄在各自的 `run_info.json`。執行時另加入終端進度輸出，推論結果依當時的原始輸出保存。摘要提供基本指標，信賴區間由 YUZI 根據逐圖分數分析。

## 依 comparison 分組的正式 test ROC-AUC

以 `sample_id` 將預測接回 `data/test_manifest.csv` 的 `comparison` 欄位，假圖為正類；同分的真假影像配對各計半次。GAN 包含 500 張 140k FFHQ 真人與 500 張 StyleGAN 假圖。DFF 包含 500 張 wiki 真人、500 張 text2img 與 500 張 inpainting 假圖。

| 模型 | GAN ROC-AUC | DFF ROC-AUC |
| --- | ---: | ---: |
| CNNDetection | 0.912708 | 0.600102 |
| SyntheticSight | 1.000000 | 0.516642 |
| UnivFD | 0.903212 | 0.846074 |

![三模型正式 test 的 GAN 與 DFF ROC-AUC](../../figures/formal_comparison_auc.png)

ROC-AUC 使用相同的逐圖分數計算，與官方或 pilot Youden 分類門檻無關。DFF 此處合併兩類生成圖，後續分析應再分別與 wiki 真人比較；DFF 的同一人物／配對關係也應納入信賴區間設計。此表尚未計算信賴區間，數值不代表模型間差異已具有統計顯著性。

完整數值、清單與預測檔 SHA-256 見 [comparison_auc.json](comparison_auc.json)。從專案根目錄執行以下命令可對單一模型重算；程式會核對 sample_id、標籤、來源、切分和生成器欄位。

```bash
python -m tools.comparison_auc --manifest data/test_manifest.csv --predictions docs/validation/formal_results/cnndetection/predictions.csv
```

140k 重疊查核已由團隊確認，具體查核範圍與結果尚待補入稽核紀錄。UnivFD 的 CLIP 預訓練資料重疊無法核實。
