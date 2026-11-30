# 第二階段工作計畫

三模型已在 ARM64 CPU 通過 10 張真／假人臉 smoke，並完成 600 張 pilot 推論。正式清單目前有 2,500 張，使用 `split=test`。各人可以用 pilot 開發與驗收流程。正式評估使用共同定版的清單、權重、前處理和門檻。[第一階段驗收與 pilot](PHASE1_INTEGRATION.md#yuzi-共用清單驗收與-pilot) · [正式清單來源](../data_prep/README.md#清單內容)

## 四人的工作區

| 主責 | 工作區與現況 | 第一個交付 | 正式交付 |
| --- | --- | --- | --- |
| DA | [逐圖推論](../experiments/performance/run.py)可執行，[特徵與 TCAV](../experiments/features/run.py)有共用入口，待實作。 | 將三份 pilot 分數和執行紀錄交給 YUZI／WEI。與 HSIANG 驗收 ROI，與 YUZI 確認特徵定義。 | 三模型正式 `predictions.csv`、逐圖特徵表、CNNDetection 皮膚平滑 TCAV 與對照結果。 |
| HSIANG | [遮擋與擾動](../experiments/occlusion/run.py)有共用入口，待實作。 | W3 前段交共用 ROI／Mask 給 DA。以 pilot 驗收各區域、同面積隨機區域及定位失敗。 | 三模型的配對擾動分數、分類翻轉率及對照，交 DA／WEI，並協調報告整合。 |
| WEI | [XAI](../experiments/xai/run.py)有共用入口，待實作。 | 用 pilot 分數挑少量代表例，先試兩個 CNN 的 Grad-CAM 及三模型 IG。 | CNN Grad-CAM、三模型 IG、代表例 LIME，並用 HSIANG 的配對分數檢查熱圖。全面 ViT Grad-CAM 為延伸項目。 |
| YUZI | [資料準備](../data_prep/README.md)和清單已齊。效能分析入口待新增於 `experiments/performance/`，可先在 `notebooks/performance/` 試算。 | 用 pilot 分數驗證分組指標、95% 信賴區間和 FP/FN 清單。與 DA 敲定特徵欄位，與 WEI 確認 140k 重疊狀態。 | 正式效能、95% 信賴區間、FP/FN 清單、特徵組間統計及分數相關分析。 |

四人從包含第一階段三模型整合的同一個 `main` commit 開各自的分支。資料與權重依 [專案使用指南](../GUIDELINES.md#2-準備三模型與共用資料)準備。遮罩、CSV 與結果欄位依 [共用契約](../INTERFACE_CONTRACT.md#5-第二階段交付格式)驗收。特徵計算目前由 DA 主責。若 DA 進度需要啟用原分工的備案，特徵計算交回 YUZI，正式推論仍由 DA 負責。

## W3 小樣本交接

1. **DA → YUZI、WEI**　交三模型 pilot 的 `predictions.csv`、`summary.json`、`run_info.json`、共同清單和候選門檻 JSON。接收方核對每個模型都有 600 個相同的 `sample_id`。候選門檻保留完整精度。
2. **HSIANG → DA**　用同一批 pilot 樣本交 ROI／Mask 的最小可跑案例和版本。定位成功者檢查遮罩尺寸與座標。定位失敗者檢查 `roi_failed` 與下游留列。DA 再用同一批資料試算對稱度、平滑度和紋理。
3. **YUZI → WEI**　用 pilot 分數先驗收 FP/FN 清單格式。正式清單按模型與門檻區分，WEI 依 `sample_id` 取圖。HSIANG 同步準備可用同一批樣本對照的擾動結果。

Pilot 交接包名為 `phase2_pilot_handoff.zip`。解壓到獨立資料夾，使用包內的 `data/pilot_manifest.csv` 與 `results/` 分析；要看圖時依 `sample_id` 對到自己 checkout 的清單。包內路徑以 repo 根目錄為基準，影像和權重使用各自 checkout 的副本。

## 正式執行前確認

- **共用清單**　WEI 主責 SyntheticSight 的 140k 訓練／驗證重疊核對，YUZI 記錄逐圖查核結果、排除已知重疊並標記無法核實的範圍。YUZI 交一份定版清單及 SHA-256 給 DA。報告註明 UnivFD 的 CLIP 預訓練影像重疊無法核實。
- **門檻**　共用推論先沿用 adapter 的官方門檻。DA／YUZI 在檢視正式結果前確認是否並列 pilot Youden 候選，並固定規則、完整精度、權重和前處理。若並列，以同一份 `score_fake` 計算分類，保留 SyntheticSight 的 140k pilot 來自上游曾用於選模型及門檻的 `valid` 切分這項限制。正式 test 的用途是評估已固定的方案。
- **GPU**　DA 在預定的 CUDA／Colab 環境先驗收三模型 smoke，記錄 GPU、套件版本、batch size、耗時與峰值 VRAM，再排正式推論、擾動、XAI 和 TCAV。先量 UnivFD，梯度方法各自測量。前處理與統計可並行用 CPU。

## W3–W6 正式產出

DA 用三份 [正式設定範本](../GUIDELINES.md#2-準備三模型與共用資料)跑共同清單，按模型分目錄交三份分數。YUZI 以 FFHQ 對 StyleGAN、wiki 對 text2img、wiki 對 inpainting 分別報告分組 AUC，各組都含真、假圖。

HSIANG 用同一批影像比較原圖、區域遮擋、局部平滑與同面積隨機對照。DA 用共用 ROI 和平滑設定建立原圖／平滑圖的 TCAV 概念配對，排除近重複，按人物或來源隔離 CAV 訓練與最終評估，並記錄方法、對照組和種子。WEI 用已交付的誤判清單與擾動分數完成案例分析。

各人將結果、圖表、設定與限制交給 HSIANG 統整。正式交付保存在小組共用位置，按執行批次區分，並附上程式 commit、清單版本及執行紀錄。原始圖、模型權重與 `results/` 由小組共用儲存空間交接。
