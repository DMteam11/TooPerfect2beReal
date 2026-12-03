# 三模型正式測試結果

## 現行正式評估

現行 [正式清單](../../../data/test_manifest.csv) 保留 2,302 張（992 真、1,310 假），排除規則與清單 SHA-256 見 [140k 稽核紀錄](../../../data_prep/audit/140k_overlap_v2/README.md)。三模型沿用既有逐圖分數，依新版 `sample_id` 篩選。門檻與原批次相同。

| 模型 | GAN ROC-AUC（493 真、312 假） | DFF ROC-AUC（499 真、998 假） |
| --- | ---: | ---: |
| CNNDetection | 0.922011 | 0.600198 |
| SyntheticSight | 1.000000 | 0.515916 |
| UnivFD | 0.902793 | 0.845985 |

假圖為正類，同分的真假配對各計半次。DFF 此處合併兩類生成圖。表格提供點估計，效能報告的信賴區間及 FP／FN 由 YUZI 以新版清單更新。

## 既有逐圖分數（原始 2,500 張批次）

本目錄的六份 `predictions.csv`、各目錄的 `summary.json`、`run_info.json`，以及 [comparison_auc.json](comparison_auc.json) 和 [原始 AUC 圖](../../figures/formal_comparison_auc.png) 都對應原始 2,500 張批次。原始清單 commit 和 SHA-256 見[新版執行紀錄](../../../data_prep/audit/140k_overlap_v2/run_info.json)。使用現行清單重算時，先按 `sample_id` 留下新版影像的預測列，並檢查篩選後的 ID 集合與現行清單一致。

各模型原名稱目錄使用官方門檻，`_pilot_youden` 目錄使用 600 張 pilot 選出的 Youden 門檻。兩組的 `score_fake` 相同，後者由前者逐圖分數重新分類。`pilot_thresholds_youden.json` 保留完整門檻和 pilot 分析資訊。SyntheticSight 的 140k pilot 使用上游曾用來選模型及門檻的 validation 資料。

三模型的推論與梯度介面基於 commit `7463396`，權重、前處理和 ARM64 CPU 裝置記錄在各自的 `run_info.json`。
