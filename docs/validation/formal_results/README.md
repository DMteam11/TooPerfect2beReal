# 三模型正式測試結果

正式測試清單包含 2,302 張（992 真、1,310 假），SHA-256 為 `24fedac17b7744076c4380f28be67a635c8475d9986c7ca504db0db3451f3443`。清單排除規則見 [PR #12](https://github.com/DMteam11/TooPerfect2beReal/pull/12)。

三模型沿用原始 2,500 張批次的逐圖分數，以 `sample_id` 篩選正式清單，再計算以下 ROC-AUC。假圖為正類，同分的真假配對各計半次。

| 模型 | GAN ROC-AUC（493 真、312 假） | DFF ROC-AUC（499 真、998 假） |
| --- | ---: | ---: |
| CNNDetection | 0.922011 | 0.600198 |
| SyntheticSight | 1.000000 | 0.515916 |
| UnivFD | 0.902793 | 0.845985 |

![三模型正式 test 的 GAN 與 DFF ROC-AUC](../../figures/formal_comparison_auc.png)

DFF 此處合併 text2img 與 inpainting。信賴區間及 FP／FN 由 YUZI 依新版清單更新。

各模型目錄的 `predictions.csv`、`summary.json` 和 `run_info.json` 保留原始 2,500 張批次。原名稱目錄使用官方門檻，`_pilot_youden` 目錄使用 pilot Youden 門檻，兩組的 `score_fake` 相同。SyntheticSight 的 140k pilot 使用上游曾用來選模型及門檻的 validation 資料。

[comparison_auc.json](comparison_auc.json) 記錄清單與原始預測檔 SHA-256 和篩選筆數。可從專案根目錄重算單一模型：

```bash
python -m tools.comparison_auc --manifest data/test_manifest.csv --predictions docs/validation/formal_results/cnndetection/predictions.csv --allow-extra-predictions
```

三模型推論基於 commit `7463396`，權重、前處理和裝置記錄在各自的 `run_info.json`。
