# 第二階段：遮擋與平滑（HSIANG）

**負責人**：HSIANG
**程式位置**：`experiments/occlusion/`（實驗 `run.py`、`perturb.py`；分析 `analyze.py`、`plots.py`、`cross_check.py`）、`tools/merge_perturbations.py`
**分支**：`hsiang/occlusion`（實驗）、`hsiang/occlusion-analysis`（強度對照與分析）

## 1. 目前狀態

| 項目 | 狀態 |
|---|---|
| 遮擋與平滑函式、主流程、單元測試 | 完成 |
| 平滑方法與強度 | 採用 DA 的設定（`da/tcav` 分支），light、medium、strong 皆已跑完 |
| 門檻 | 兩組：`official` 與 `pilot_youden` |
| pilot 600 張（三模型） | 完成，合併後 72,000 列通過檢查 |
| 正式 2,302 張（三模型） | 完成，合併後 276,240 列通過檢查，ROI 失敗 54 張 |
| 平滑強度對照 light、medium（三模型） | 完成，合併後 110,496 列通過檢查 |
| 結果分析（翻轉率、對照比較、分組、圖表） | 完成，主要發現見第 8 節 |

正式結果分兩個檔，欄位相同、列鍵不重疊：遮擋與 strong 平滑（276,240 列），以及 light、medium 平滑（110,496 列）。`results/` 不進 git；兩個結果檔與各模型的 `run_info.json` 放在小組共用雲端。

## 2. 區域定義

| 區域 | 定義 |
|---|---|
| `eyes`、`mouth`、`cheeks` | `roi_v1` 的遮罩 |
| `forehead` | DA 的 `forehead_mask()`，與 `roi_v1` 的 background、皮膚分割取交集；有效像素不足時不產生 |
| `skin`（實驗組） | `cheeks ∩ 可見皮膚` ∪ 可見額頭，與 DA 的實驗相同 |
| `background`（對照組） | `roi_v1` 的 background，扣掉可見皮膚與額頭的幾何範圍，與 DA 的實驗相同 |
| `left_half`、`right_half` | 臉部中以雙眼中點為界的左右兩半 |

遮擋會對以上 8 個區域各做一次，並產生同面積隨機位置的對照（由 `roi.build_controls` 產生，依 `roi_v1` 規則）。`skin` 與 `background` 的對照依規則不產生。

## 3. 擾動方法與參數

**遮擋**（所有 8 個區域）

| 參數 | 值 | 狀態 |
|---|---|---|
| 灰階值 | 127 | 暫定，HSIANG 的預設值 |

**平滑**（只做 `skin` 實驗組與 `background` 對照組）

依 DA 的正式設定，見 `da/tcav` 分支的 `docs/TCAV_EXPERIMENTS.md`。

| 方法 | light、medium | strong |
|---|---|---|
| `frequency`（頻帶衰減）：Gaussian 亮度差 | σ 0.5 與 σ 2.5 | σ 0.5 與 σ 3.5 |
| `bilateral`（雙邊濾波）：直徑、色彩 σ、空間 σ | 13、0.045、3 | 17、0.09、5 |
| 混合權重 | 0.35、0.65 | 1.0 |

共同規則：
- 亮度差乘上羽化權重（遮罩內由邊界向內 6 像素線性上升，遮罩外為 0），加回 RGB。
- 背景對照的權重分布與皮膚相同（DA 的 `match_background_alpha`）。
- 皮膚的有效條件：額頭 Laplacian 有效，且羽化後權重大於 0.9 的像素至少 300 個。不符合時，該圖的平滑列留空。

## 4. 門檻

每個擾動各產生兩列：
- `official`：各模型的官方門檻（CNNDetection 為 0.5）。
- `pilot_youden`：用 pilot 資料算出的候選門檻，來源是 `docs/validation/formal_results/pilot_thresholds_youden.json`。DA 與 YUZI 的正式分析也使用這兩組門檻，本實驗兩組都報告。

## 5. 執行方式

單一模型（以 pilot 為例）：

```
python run.py --config configs/occlusion.<model>.pilot.local.json
```

設定檔格式見 `configs/occlusion.smoke.local.json`，`experiment` 填 `occlusion`，`split` 填 `pilot` 或 `test`。light、medium 的 `experiment` 填 `occlusion_strength`（設定 `perturb_strength_v1.json`）。

三個模型合併並檢查：

```
python -m tools.merge_perturbations \
  --inputs results/<run>/cnndetection results/<run>/syntheticsight results/<run>/univfd \
  --out results/<run>/merged --expected-samples 600 --expected-failed 12
```

上面是 pilot 的數字；正式清單用 `--expected-samples 2302 --expected-failed 54`。

檢查項目：列鍵不重複、`delta_score` 與分數一致、三模型的 `sample_id` 集合相同、ROI 失敗圖數符合預期。

## 6. 輸出

| 檔案 | 內容 |
|---|---|
| `perturbations.csv` | 契約第 5 節的欄位，每列為 `(sample_id, model, perturbation_id, threshold_id)` |
| `occlusion_plan.json` | 本次執行的擾動清單與門檻 |
| `run_info.json` | 清單、切分、模型、權重 SHA-256、前處理、裝置、門檻來源、PyTorch 版本 |

`perturbation_id` 格式為 `區域|real或ctl|方法|強度`，例如 `eyes|real|occlude|127`、`skin|real|frequency|strong`、`background|ctl|bilateral|strong`。

原實驗每張圖 20 組擾動（遮擋 16 組 + strong 平滑 4 組），強度對照另有 8 組，各乘兩組門檻。

## 7. 測試

```
python -m unittest tests.test_occlusion tests.test_occlusion_run tests.test_merge_perturbations tests.test_occlusion_analyze
```

## 8. 主要發現

以下是**區域敏感度**：某區域被改動後分數怎麼變。它不表示模型看到了某種特定缺陷。「往假」指假圖分數上升。

1. **擾動的影響方向依模型而不同**，沒有哪個區域在三個模型上有相同效果。遮擋時 UnivFD 往假、SyntheticSight 往真；CNNDetection 往真（遮背景在 logit 尺度例外）。
2. **UnivFD 遮眼、嘴的反應明顯不同於隨機區塊，五個來源分組方向一致。** 遮嘴平均 +0.03，同形狀隨機區塊 +0.24；遮眼 +0.04 對 +0.22。
3. **皮膚平滑與背景平滑的差距隨強度擴大，方向依模型而不同。** CNNDetection、UnivFD 的皮膚比背景更往假，SyntheticSight 更往真。這是全體平均的趨勢，個別分組有例外（見 9.5）。
4. **SyntheticSight 的平滑效果依圖片來源而定**，主要出現在 DFF 三組（含真圖 wiki），不能歸因於生成方法。

## 9. 結果

### 9.1 分析方法

- `delta = 改後分數 − 原圖分數`。
- 配對差：遮擋為「指定區域 − 隨機區塊」，平滑為「皮膚 − 背景」，只用兩邊都有分數的圖。
- 95% CI 為 percentile bootstrap，2,000 次、種子 2026，以 `identity_key` 為抽樣單位。
- Wilcoxon signed-rank 加 Holm 校正，每個模型與尺度一組；light、medium 另成一族，不改變原有比較的校正值。樣本大，p 值只作輔助。
- CNNDetection 分數多接近 0，另算 logit 尺度。該模型沒有剛好 0 或 1 的分數，不需截斷。
- 有效張數：多數遮擋配對 2,241–2,248；額頭 2,112；平滑 2,111。

### 9.2 總覽與翻轉率

![各擾動的平均分數變化](figures/occlusion_delta_heatmap.png)

![翻轉率，pilot_youden](figures/occlusion_flip_rates_pilot_youden.png)

翻轉率分兩個方向，分母是原圖被模型判為該類的張數（不是實際標籤）。`pilot_youden` 下的幾個例子：

| 模型 | 遮背景 | 遮皮膚 |
|---|---|---|
| CNNDetection | 判真→假 557／1,058；判假→真 229／1,190 | 判假→真 685／1,189 |
| SyntheticSight | 判假→真 650／701 | 判假→真 500／701 |
| UnivFD | 判真→假 950／961 | 判真→假 900／960 |

背景影響大，表示模型的反應不只來自臉；但背景面積大且沒有對照，不能據此說背景比臉重要。

官方門檻的版本見 [翻轉率（official）](figures/occlusion_flip_rates_official.png)。該門檻下 CNNDetection 只判約 14 張為假，其「判假→真」比例不宜引用。

### 9.3 指定區域與隨機區塊

![指定區域對隨機區塊](figures/occlusion_region_vs_control.png)

平均配對差（\* 表示 95% CI 含 0）：

| 區域 | CNNDetection（logit） | SyntheticSight | UnivFD |
|---|---|---|---|
| 眼 | +0.75 | −0.005\* | −0.184 |
| 嘴 | +1.41 | +0.012 | −0.212 |
| 臉頰 | +0.66 | −0.018 | −0.113 |
| 額頭 | +1.38 | +0.006\* | +0.122 |
| 左半臉 | +2.11 | +0.069 | −0.078 |
| 右半臉 | +1.57 | +0.084 | +0.027 |

- 差值表示「和遮別處不同」，不能直接讀成該區域比較重要。UnivFD 遮眼、嘴時，分數變化比遮隨機區塊**小**。
- CNNDetection 遮臉部區域時，分數下降都比遮隨機區塊少。機率尺度的差值很小（最大約 0.003）。
- SyntheticSight 的中位數差多在 10⁻⁴ 以下，平均值由少數圖片拉動。臉頰的平均差為負，中位數卻略正（67% 的圖為正）。

### 9.4 平滑：皮膚與背景、強度對照

![平滑強度對照](figures/occlusion_smoothing_strength.png)

平均配對差「皮膚 − 背景」（頻帶／雙邊），所有 95% CI 都不含 0：

| 模型 | light | medium | strong |
|---|---|---|---|
| CNNDetection（logit） | +0.25／+0.24 | +0.56／+0.42 | +1.24／+0.87 |
| SyntheticSight | −0.007／−0.009 | −0.019／−0.019 | −0.042／−0.035 |
| UnivFD | +0.018／+0.015 | +0.039／+0.036 | +0.049／+0.051 |

- 背景的反應也隨強度上升（SyntheticSight、CNNDetection、UnivFD 皆往假），不能只看皮膚。SyntheticSight 的皮膚往真、背景往假。
- light、medium 只差混合權重，strong 另換了較強的濾波參數，所以這不是單一變因的劑量反應。
- UnivFD 在 medium 到 strong 增幅變小，兩者的頻帶 CI 重疊。
- strong 的圖：[皮膚對背景](figures/occlusion_skin_vs_background.png)。

### 9.5 來源分組（探索性）

![各來源分組的配對差](figures/occlusion_by_group.png)

比較組合很多，只看效果量與 CI。組間差異也可能來自格式或解析度，不一定來自真假。

- **UnivFD**：眼、嘴、臉頰、額頭五組方向一致。例外是 StyleGAN 組的平滑：頻帶的差在 light、medium、strong 為 +0.021、+0.036、−0.032。
- **CNNDetection**：各組幾乎都是正值（例外為 text2img 的臉頰，接近 0），平滑差在各組隨強度增加。
- **SyntheticSight**：平滑差主要出現在 wiki、text2img、inpainting（strong 約 −0.04 到 −0.07），FFHQ、StyleGAN 接近 0。FFHQ 原圖分數中位數約 0.000005，機率尺度看不出變化，不等於沒有反應。

### 9.6 正臉敏感度檢查

只用 `pose_ok_15` 的圖（遮擋約 1,510 張、平滑 1,416 張），主要配對的方向全部不變。變化較大的是 CNNDetection 臉頰（logit +0.66 → +0.30）。此檢查沒有直接確認臉頰遮罩是否蓋到眼鏡，且正臉子集的來源比例和全體不同。

## 10. 交叉核對

| 對象 | 版本 | 結果 |
|---|---|---|
| WEI `hsiang_cohort_2302_summary.csv` | `9dd095a` | 270 列：張數與翻轉數相同，其他數值差異在四捨五入位數 |
| DA `TCAV_TEST.md`（Test 配對影像平滑，CNNDetection） | `99417c8` | strong 的 logit 平均變化差距在 0.004 內，上升比例在 0.4 個百分點內；彙總層級比對，樣本差 1 張 |

DA 已用 CNNDetection 做過皮膚與背景的描述性比較，本實驗補上三模型、CI、檢定與強度對照。DA 的結論是平滑方向常推高 fake logit，但其置換對照不足以歸因於皮膚平滑；本實驗皮膚大於背景的結果可作補充，仍受下列紋理限制。DA 正式 test 只用 strong，light、medium 沒有可比的正式數字。

## 11. 限制

- 隨機對照是**相同形狀**的遮罩平移到影像內任一處、不與原區域重疊，可能落在背景或頭髮上。落點比例未統計。
- 背景與整塊皮膚的遮擋沒有對照（面積大，平移不出不重疊的位置）。
- 皮膚與背景原本的紋理不同，同一濾波實際磨掉的量也不同。
- ROI 失敗 54 張，其中 inpainting 50 張，有選擇偏誤。額頭與平滑的缺漏更多：inpainting 只有 407／499、wiki 457／499。依程式規則主要應為額頭可用面積不足，但結果檔未記錄逐張原因。
- 側臉的臉頰遮罩可能蓋到眼鏡等非皮膚處。
- 遮擋只有灰階 127 一種；強度對照只適用平滑。
- 原圖分數與 DA 的正式預測有小差異（每個模型與門檻最多 2 張判定不同）。執行裝置與 PyTorch 版本不同，成因未驗證。

## 12. 結果索引

表格在 `docs/validation/occlusion/`：

| 檔案 | 內容 |
|---|---|
| `valid_n.csv`、`paired_n.csv` | 各擾動與配對比較的有效張數 |
| `delta_stats.csv` | delta 平均、中位數、CI（含 CNNDetection logit） |
| `flip_rates.csv` | 兩個門檻的雙向翻轉率 |
| `paired_stats.csv` | 全體配對差、CI、Wilcoxon、Holm |
| `group_paired_stats.csv`、`group_differences.csv` | 分組配對差，及假圖組減同來源真圖組 |
| `frontal_paired_stats.csv` | 正臉子集的配對差 |
| `cross_check_wei.csv`、`cross_check_da.csv`、`cross_check_refs.json` | 交叉核對結果與對方版本 |
| `run_info.json` | 輸入、清單、姿勢檔的 SHA-256、種子、門檻、套件版本、程式 commit |

圖在 `docs/figures/`：`occlusion_delta_heatmap`、`occlusion_flip_rates_pilot_youden`、`occlusion_flip_rates_official`、`occlusion_region_vs_control`、`occlusion_skin_vs_background`、`occlusion_smoothing_strength`、`occlusion_by_group`（皆為 `.png`）。

## 13. 重現分析

只需 CPU。兩個結果檔放在 `results/formal_occlusion_merged/` 與 `results/formal_strength_merged/`。

```
python -m pip install -r requirements-analysis.txt
python -m experiments.occlusion.analyze
python -m experiments.occlusion.plots
git fetch && python -m experiments.occlusion.cross_check
```

表格由 commit `c857cdd` 產生；清單 SHA-256 為 `24fedac17b7744076c4380f28be67a635c8475d9986c7ca504db0db3451f3443`。

## 14. 尚未完成

- **逐圖數值比對**：平滑是依 DA 的公式重新實作，只做過彙總層級比對（第 10 節）。
- **目視抽查**：只看過少量 pilot 樣本（`tools/visualize_occlusion.py`）。
- 全組圖表、設定與限制的整合。
