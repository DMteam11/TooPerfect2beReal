# 固定 LR 的 18 組皮膚平滑 CAV

本輪固定 L2＝0.1、Adam 學習率 0.01、800 epoch，完整比較 layer1–3、雙邊濾波／頻帶衰減，以及真圖／假圖／平衡混合概念集。所有訓練及跨方法投影均使用本輪 CAV 和同一份影像抽取參數紀錄。

## 資料與重抽樣

- pilot 輸入 600 張，合格 558 張，共用留出 109 張（37 真、72 假）。
- 真圖、假圖、平衡混合各用 149、300、288 組訓練配對。混合組真、假各 144，FFHQ／Wiki 各 72，StyleGAN／text2img／inpainting 各 48。
- 人物、DFF 三元組及 pHash 近重複群組都放在同一切分，與前輪切分完全一致。
- 每組 30 次群組 bootstrap，三層及兩種濾波共用同一訓練來源的重抽樣 ID 清單。每次的標準化只使用抽中的訓練圖。
- activation 取區塊 ReLU 後輸出，空間平均為 256、512、1,024 維。逐特徵平均與標準差由訓練原圖／高度配對估計，標準差下限 0.0001。LR 權重轉回原 activation 座標並正規化後保存。
- 只讀 pilot 圖，沿用 d331632 稽核的 198 筆排除決策。模型、影像與參數雜湊見 extraction_inputs.json。

## 磨皮版本

沿用預覽參數。輕、中、高混合權重為 0.35、0.65、1.0，遮罩內做 6 像素羽化，逐張檢查遮罩外像素完全一致。

| 方法 | 輕度／中度 | 高度 |
|---|---|---|
| 雙邊 | diameter 13、sigmaColor 0.045、sigmaSpace 3 | diameter 17、sigmaColor 0.09、sigmaSpace 5 |
| 頻帶 | Gaussian σ 0.5 與 2.5 像素差 | Gaussian σ 0.5 與 3.5 像素差 |

三層重新抽取，layer3 與前輪相同影像版本逐值一致。高度同時更改了濾波參數，完整順序衡量這三組實際設定的效果。

## 比較結果

BCE／準確率比較原圖與高度配對。完整順序要求原圖 < 輕度 < 中度 < 高度。跨方法使用同一條本輪 CAV 投影本輪另一種磨皮，cosine 比較重抽樣與完整訓練 CAV。

| 層 | 訓練集 | 濾波 | BCE 訓練／留出 | 留出準確率 | 同方法順序 | 跨方法順序 | cosine 中位數（範圍） |
|---|---|---|---:|---:|---:|---:|---:|
| layer1 | 真圖 | 雙邊 | 0.522／0.544 | 74.3% | 109/109 | 109/109 | 0.926（0.869–0.958） |
| layer1 | 真圖 | 頻帶 | 0.523／0.549 | 76.1% | 109/109 | 109/109 | 0.948（0.911–0.969） |
| layer1 | 假圖 | 雙邊 | 0.485／0.511 | 78.0% | 109/109 | 109/109 | 0.958（0.932–0.978） |
| layer1 | 假圖 | 頻帶 | 0.487／0.515 | 77.5% | 109/109 | 109/109 | 0.969（0.949–0.983） |
| layer1 | 混合 | 雙邊 | 0.526／0.538 | 74.3% | 109/109 | 109/109 | 0.941（0.907–0.963） |
| layer1 | 混合 | 頻帶 | 0.522／0.540 | 75.2% | 109/109 | 109/109 | 0.957（0.927–0.971） |
| layer2 | 真圖 | 雙邊 | 0.223／0.360 | 84.9% | 109/109 | 109/109 | 0.906（0.798–0.949） |
| layer2 | 真圖 | 頻帶 | 0.217／0.341 | 86.2% | 109/109 | 109/109 | 0.905（0.814–0.951） |
| layer2 | 假圖 | 雙邊 | 0.257／0.331 | 86.7% | 109/109 | 109/109 | 0.913（0.841–0.959） |
| layer2 | 假圖 | 頻帶 | 0.238／0.307 | 85.8% | 109/109 | 108/109 | 0.911（0.840–0.950） |
| layer2 | 混合 | 雙邊 | 0.275／0.321 | 87.2% | 109/109 | 109/109 | 0.908（0.758–0.950） |
| layer2 | 混合 | 頻帶 | 0.254／0.298 | 89.9% | 109/109 | 108/109 | 0.909（0.771–0.955） |
| layer3 | 真圖 | 雙邊 | 0.140／0.367 | 84.4% | 108/109 | 107/109 | 0.700（0.447–0.844） |
| layer3 | 真圖 | 頻帶 | 0.127／0.297 | 85.3% | 107/109 | 109/109 | 0.770（0.342–0.880） |
| layer3 | 假圖 | 雙邊 | 0.143／0.298 | 87.6% | 107/109 | 106/109 | 0.750（0.324–0.914） |
| layer3 | 假圖 | 頻帶 | 0.122／0.250 | 90.4% | 107/109 | 106/109 | 0.766（0.475–0.881） |
| layer3 | 混合 | 雙邊 | 0.162／0.304 | 87.2% | 109/109 | 106/109 | 0.700（0.447–0.871） |
| layer3 | 混合 | 頻帶 | 0.141／0.245 | 90.8% | 106/109 | 108/109 | 0.735（0.235–0.871） |

[Layer1 loss](figures/tcav/fixed_lr18/layer1_loss.png) · [Layer2 loss](figures/tcav/fixed_lr18/layer2_loss.png) · [Layer3 loss](figures/tcav/fixed_lr18/layer3_loss.png) · [Bootstrap cosine](figures/tcav/fixed_lr18/bootstrap_cosines.png) · [投影檢查](figures/tcav/fixed_lr18/projection_checks.png)

layer1 的 cosine 中位數約 0.926–0.969，同方法及跨方法投影全部為 109/109，分類準確率約 74–78%。layer2 的 cosine 中位數約 0.905–0.913，混合頻帶的留出 BCE 0.298、準確率 89.9%、跨方法順序 108/109。layer3 混合頻帶的 BCE 0.245、準確率 90.8%，cosine 中位數 0.735，最小 0.235，顯示分類表現與方向穩定性有不同趨勢。

混合頻帶的 bootstrap 彼此 cosine 中位數在 layer1、layer2、layer3分別為 0.920、0.845、0.575。完整兩兩與跨濾波 cosine 記在 summary.json。

## 進入 TCAV 的設定與限制

主候選沿用 layer3／混合／頻帶，其餘 17 組用於檢查層、概念集及濾波的影響。本輪所有 LR 設定相同，資料曾用於 pilot 開發，正式 TCAV 在獨立 2,302 張清單評估。cav_index.json 保存 18 條 CAV 與預期正式清單雜湊。

以上是 test 評估前凍結的指定。完成 test 分析後，報告改以 layer2／混合／頻帶為主要分析候選，理由與選擇時間見[正式 TCAV 報告](TCAV_TEST.md)。

正式 TCAV 將空間平均 CAV 定義為每個 feature map 位置加 v／sqrt(H×W)，讓完整擾動為單位長度。方向導數為逐空間梯度加總與 v 內積，再除以 sqrt(H×W)。這是均勻空間擾動的約定，皮膚 ROI 用於概念影像製作。已用一張留出真圖及一張留出假圖，在三層做解析梯度與中央有限差分比較，6 組均通過數值誤差檢查，記錄見 gradient_check.json。

本輪檢查概念表示。fake logit 的敏感度及統計檢定由後續 TCAV 計算。正式分析須並列隨機／打亂標籤概念和非皮膚平滑對照，按真、假與來源報告，並量測跨重抽樣 CAV 的 TCAV 變化。

## 重跑與結果

    git show d331632:data_prep/audit/140k_overlap_v2/decisions.csv > /tmp/tcav_decisions.csv
    TORCH_HOME=/private/tmp/tp2r-torch OMP_NUM_THREADS=2 .venv/bin/python -m experiments.features.tcav_activations --audit /tmp/tcav_decisions.csv --output results/tcav_fixed_lr18 --layers layer1 layer2 layer3
    .venv/bin/python -m experiments.features.tcav_compare --output results/tcav_fixed_lr18 --l2 0.1 --epochs 800 --bootstraps 30
    .venv/bin/python -m experiments.features.tcav_gradient_check
    .venv/bin/python -m experiments.features.tcav_final_report

[結果目錄](../results/tcav_fixed_lr18/)含 CAV、bootstrap 向量及 ID、loss.csv、heldout_projections.csv、comparison.csv、summary.json 及 cav_index.json。[先前實驗](TCAV_EXPERIMENTS.md)保留歷史設定。
