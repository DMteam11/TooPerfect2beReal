# WEI 第二階段｜三模型 XAI

本階段比較 SyntheticSight、CNNDetection 和 UnivFD 在判斷真假時，哪些影像區域得到較多歸因。分析分成三部分：**Pilot 600 張的整體分布、正式測試的 7 個代表案例，以及 2,302 張正式圖的錯誤分層**。比較沿用團隊的模型權重、前處理與 `pilot_youden` 門檻。

## 主要發現

- **眼周是三個模型的共同歸因區域。** 三模型的 IG 都在眼周集中正向和負向歸因。以 UnivFD 為例，兩個方向都是 **2.27 倍**。UnivFD 的 LIME 則在眼周呈現 **2.93 倍正向密度、0.19 倍負向密度**。
- **CNNDetection 會因方法不同而指向不同區域。** Grad-CAM 的正向歸因偏向背景（**1.37 倍**）。IG 的眼周正向與負向密度分別是 **1.60 倍、1.74 倍**。
- **錯誤會隨影像條件改變。** 正式 Wiki 真人圖中，放大至少兩倍的影像被 CNNDetection 判成假圖的比例是 **83.1%**，放大低於兩倍的是 **41.1%**。這是分組觀察，可用來選案例與提出假設。

## 方法｜數值怎麼看

**模型輸出有兩種數值。** `fake_logit` 是轉換前的判假分數，越大越偏向假圖。`score_fake` 是對 logit 做 sigmoid 後的 0–1 分數。案例表用 `score_fake` 搭配固定門檻決定判真或判假。Grad-CAM 和 IG 解釋 logit，LIME 解釋 0–1 分數。

### Grad-CAM｜看卷積層的熱區強度

用判假 logit 對卷積特徵的梯度，替各特徵通道加權。加權後保留正值，形成區域熱圖。**值越高，表示該層在這一帶對判假的正向訊號越強。** 0 表示這張圖在該位置沒有顯示正向訊號。疊圖以每張圖的最大值縮放，亮度適合用來看同一張圖的熱區位置。這次在 SyntheticSight 和 CNNDetection 使用 `layer4`，程式也支援 `layer3`。

### Integrated Gradients（IG）｜看相對參考圖的 logit 貢獻

從模糊參考圖走到原圖，沿途累積梯度，得到每個像素的有號貢獻。**正值推高判假 logit，負值拉低判假 logit**，方向以這張參考圖為基準。本次用半徑 12 px 的高斯模糊圖，pilot 用 96 步，正式案例用 192 步。UnivFD 的 B1、B3 另驗 384 步。

用**絕對積分殘差**檢查數值是否收斂。先算所有輸入歸因的總和，再減去「原圖 logit 減參考圖 logit」，最後取絕對值。越接近 0，總歸因越符合這個分數差。UnivFD 的 B3 在 384 步後仍有 **0.687** 的殘差，判讀其像素細節時要保留這項限制。

### LIME｜看保留小區塊時的分數變化

在中央 224×224 把影像切成 SLIC 小區塊，多次用各區塊自己的平均 RGB 填平其中一部分。把這些版本的 `score_fake` 用局部線性模型擬合。**係數為正，表示保留該區塊時，擬合模型給的判假分數較高。係數為負則較低。** 本次固定 seed 2026，pilot 用 256 組遮蔽，正式案例用 1,024 組。

用 **R²** 看局部線性模型能重現多少遮蔽實驗中的分數變化。越接近 1，擬合越好。比如 pilot 上 CNNDetection 的中位數是 **0.18**，因此它的 LIME 熱區適合作為待查線索。這個 R² 來自用於擬合的遮蔽版本。

### 區域統計與模糊對照

- **區域歸因密度**＝該區域的歸因占比 ÷ 面積占比。**1.00** 是面積基準，所以眼周密度 **2.27 倍**代表該方向的歸因在眼周較集中。圖中是逐圖算完再取中位數。正負兩邊各自正規化，三種方法的原始熱圖數值也有不同尺度。
- **模糊對照的 `drop`**＝原圖 logit − 模糊後 logit。正值表示模糊後判假傾向下降，負值表示上升。和同圖隨機區塊的 `drop` 比較，可判斷這次操作在所選熱區的效果是否較大。

熱圖投影回原始 256×256 RGB 座標。UnivFD 使用中央 224×224 裁切，裁切範圍外的歸因值為零。逐圖數值、設定及驗證見[熱圖索引](validation/xai/formal_heatmap_index_2302.csv)與[執行紀錄](validation/xai/formal_verification_2302.json)。

## Pilot 600 張｜熱圖集中在哪裡

600 張包含 200 張真圖和 400 張假圖。兩個 CNN 跑 Grad-CAM，三模型都跑 IG 和 LIME，共 **4,800 張熱圖**。共有 **588 張**可用 `roi_v1` 定位眼周、嘴部、臉頰、皮膚及背景，其中 **558 張**的額頭符合 DA `face_features_v1` 的範圍檢查。兩個面板使用共同的中央 224×224 座標與 `roi_v1` 五區。圖中的背景沿用 `roi_v1` 的範圍。額頭另在補充統計中分析。

![Pilot 三模型的正向與負向歸因密度中位數，兩面板使用相同五區與從零開始的色階。](figures/xai_pilot_roi_signed.png)

每張圖依方向計算「區域內歸因占比 ÷ 區域面積占比」，再取中位數。**1.00** 代表與面積占比相同，低於 1.00 代表該方向的歸因占比較低。兩邊各自按該方向的歸因總量正規化，樣本數也可能不同，因此不能直接相減來推論淨影響。Grad-CAM 的負向欄以灰色短線標示。

### 從圖上可以看到什麼

- **眼周在 IG 的兩個方向都較集中。** 三個模型的眼周正向密度介於 **1.60–2.27 倍**，負向也有 **1.63–2.27 倍**。眼周有局部訊號支持判假，也有局部訊號拉低判假分數。
- **嘴部是 IG 的另一個共同區域。** 三模型嘴部的正向密度在 **1.17–1.30 倍**，負向在 **1.16–1.35 倍**。這個趨勢在 IG 較一致，LIME 的嘴部正向密度則接近或低於面積基準。
- **CNNDetection 的 Grad-CAM 偏向背景。** 正向密度為 **1.37 倍**，扣除額頭後的臉外密度仍有 **1.46 倍**。所以把額頭單獨算出來後，這個觀察仍成立。
- **UnivFD 的 LIME 偏向臉內。** 眼周與皮膚的正向密度分別為 **2.93 倍、1.43 倍**，背景為 **0.69 倍**。這是該模型在 LIME 遮蔽設定下的區域分布。

LIME 擬合度的中位數 R² 為 SyntheticSight **0.33**、CNNDetection **0.18**、UnivFD **0.57**。CNNDetection 的 LIME 在這批影像上適合用來找線索，判讀時應一起看擬合度。 [Pilot 驗證與分數](validation/xai/pilot_xai_summary.json)

### 按生成方法分開看

以下比較 Pilot 的生成圖。表格列出兩個代表性的正向歸因結果，完整附表包含三模型各適用的解釋方法及正負方向。

| 正向歸因密度中位數 | StyleGAN（200 張） | 文字生圖（100 張） | 局部重繪（100 張） |
| --- | ---: | ---: | ---: |
| UnivFD · LIME · 眼周 | 3.86× | 3.17× | 1.50× |
| CNNDetection · Grad-CAM · 背景 | 1.37× | 1.38× | 1.32× |

- **UnivFD 的 LIME 在三組都偏向眼周**，但局部重繪組的眼周歸因較不集中。
- **CNNDetection 的 Grad-CAM 在三組都偏向背景**，分組後的密度介於 **1.32–1.38 倍**。

表頭是各子集的總張數。實際計算可能因 ROI 定位或該方向沒有歸因而少於總張數，詳見附表的 `n_roi`。這是 Pilot 的分組觀察，生成方法、資料來源與構圖的影響可能同時存在。 [依生成方法分組的完整正負歸因表](validation/xai/pilot_xai_by_generator.csv)

## 正式測試｜七個代表案例

從 2,302 張定版清單依固定規則選例。A 組取三模型一致判對的樣本，用各模型內的分數排名挑高信心對照。B 組取指定子集中只有一個模型判錯的樣本，FP 取判假分數最高、FN 取最低。C 組使用同一 `pair_id` 的 Wiki 原圖與局部重繪。2,500 張舊版中的 A2 和 B2 已依 140k 稽核結果換圖，另五張沿用。

| 案例 | 樣本 ID | 真值與選樣用途 |
| --- | --- | --- |
| A1 | `ffhq_3a67f83be8` | FFHQ 真人，三模型都判對 |
| A2 | `stylegan_24e98be2a4` | StyleGAN 假圖，三模型都判對 |
| B1 | `wiki_372a018ce3` | Wiki 真人，只有 SyntheticSight 誤判成假 |
| B2 | `stylegan_673376153b` | StyleGAN 假圖，只有 CNNDetection 漏判 |
| B3 | `text2img_838144cf1a` | 文字生圖假圖，只有 UnivFD 漏判 |
| C1 / C2 | `wiki_004c648356` / `inpainting_6205c2ae59` | 同一張真人照與局部重繪版，可比較三模型的前後反應 |

### 案例比較圖

每組圖左側是團隊使用的原圖，右側依模型排出 Grad-CAM、IG 和 LIME。Grad-CAM 的亮區表示正向判假歸因。IG 和 LIME 的紅橙色表示推高判假分數，藍色表示拉低判假分數。這些疊圖各自縮放，適合用來比較位置。LIME 圖下方標出 R²，方便同時檢查擬合度。

![A 組正確對照：A1 真人與 A2 StyleGAN 假圖的原圖及三種熱圖。](figures/xai_formal_cases_a_2302.jpg)

**A 組小結。** 三個模型對這組的真人和假圖都判對，但它們在 A2 指出的區域有差異。兩個 CNN 的 Grad-CAM 亮區包含髮緣或衣領，UnivFD 的 LIME 則在眼周和臉頰呈現正向歸因（R² 0.38）。這組用來對照「判定一致時，各方法指出的位置是否也一致」。

![B 組誤判案例：B1、B2、B3 的原圖及三種熱圖。每張只有一個模型判錯。](figures/xai_formal_cases_b_2302.jpg)

**B 組小結。** 三個錯誤案例的線索各不相同：

- **B1** 的真人照被 SyntheticSight 高分判假。它的 LIME 在眉眼附近出現正向區塊（R² 0.39）。
- **B2** 的 StyleGAN 假圖被 CNNDetection 漏判。它的 Grad-CAM 亮區落在左上邊緣，LIME 的 R² 只有 0.05，區塊方向宜保守解讀。
- **B3** 的文字生圖被 UnivFD 漏判。它的 LIME 在部分臉部區塊仍呈正向（R² 0.47），整體判假分數約 0.00052，低於該模型的門檻。局部正向線索可以和整體判真同時出現。

![C 組原照與局部重繪：C1、C2 的原圖及三種熱圖。](figures/xai_formal_cases_c_2302.jpg)

**C 組小結。** 同一張照片局部重繪後，CNNDetection 由判真轉判假，SyntheticSight 兩張都判真，UnivFD 兩張都判假，但判假分數從 **0.120 升到 0.995**。CNNDetection 的 Grad-CAM 在兩張都亮在髮際附近，C2 的 IG 則指向眼外側附近。這組可比較同一張來源圖的前後分數，以及兩種方法對這個變化給出的區域線索。

#### UnivFD 的 IG 步數核對（B1、B3）

![UnivFD 在 B1、B3 的 192 步與 384 步 IG 比較，附絕對殘差。](figures/xai_formal_univfd_ig_steps_2302.jpg)

**小結。** 從 192 步加到 384 步後，兩張圖的絕對積分殘差都下降，熱圖的主要分布也大致維持。

- **B1** 的殘差從 **1.016 降到 0.068**，兩版熱圖的相關係數是 **0.997**。增加步數後，歸因總和更接近原圖與參考圖的 logit 差，整體熱區分布仍很相似。
- **B3** 的殘差從 **1.123 降到 0.687**，兩版熱圖的相關係數是 **0.967**。整體分布相似，但殘差仍偏大，因此只用它描述大致熱區，像素級的細節保留不確定性。

本機另做了一次**探索性熱區模糊對照**。將正向歸因最集中的 32×32 區塊局部模糊，同張圖取 8 個等面積、不重疊的隨機區塊作對照。對 CNNDetection 的 C2，Grad-CAM 熱區模糊後判假 logit **下降 1.15**，隨機對照下降中位數 **0.33**。IG 選出的區塊在同一操作下則**上升 0.32**。這兩個結果各自適用於所選區塊及模糊設定。 [熱區模糊對照數值](validation/xai/formal_hotspot_blur_controls_2302.csv)

7 個案例共完成 **58 張熱圖**（14 張 Grad-CAM、23 張 IG、21 張 LIME）。IG 包含兩張 384 步重算。 [逐圖分數與案例](validation/xai/formal_cases_2302.csv) · [熱圖索引](validation/xai/formal_heatmap_index_2302.csv) · [正式案例 ROI 結果](validation/xai/formal_roi_with_forehead_2302.csv) · [驗證與執行設定](validation/xai/formal_verification_2302.json)

## 正式測試｜哪些條件下比較常判錯

本節使用定版 2,302 張清單及 DA 的逐圖分數與臉部特徵，結合羽姿的 FP／FN 與頭部姿勢紀錄，依影像條件分組計算錯誤率。分組數字補充前面的 XAI 案例，讓讀者看出個案之外哪些條件下更常判錯。 [羽姿的效能與特徵分析](https://github.com/DMteam11/TooPerfect2beReal/blob/main/docs/YUZI_PHASE2.md) · [本節分組與檢定表](validation/xai/error_stratification_2302.csv)

以下沿用 `pilot_youden` 門檻。百分比的分母為各列比較的樣本群。這些探索性比較可能同時反映資料來源、裁切及其他影像差異。

| 比較 | 觀察 |
| --- | --- |
| Wiki 真人，放大至少 2 倍（59 張）與低於 2 倍（440 張） | CNNDetection 誤判為假的比例是 **83.1% vs 41.1%**。 |
| `text2img`，按皮膚平滑度代理值中位數分組 | 較清晰組的漏判率較高。CNNDetection **70.8% vs 34.9%**、UnivFD **41.6% vs 14.5%**、SyntheticSight **84.4% vs 64.3%**。 |
| FFHQ 真人與 StyleGAN 假圖，依正臉條件分組 | UnivFD 在 FFHQ 的正臉組較常誤判（**30.8% vs 17.0%**），在 StyleGAN 的非正臉組較常漏判（**29.4% vs 8.2%**）。 |
| 局部重繪，依 ROI 定位成功與否分組 | 51 張定位失敗。UnivFD 在定位失敗組抓到 **49/51（96.1%）**，定位成功組的召回率是 **85.5%**。 |

## 如何重跑

自 repo 根目錄、已準備影像及權重的環境執行：

```powershell
python -m pip install -r requirements-models.txt -r requirements-xai.txt
python -m unittest discover -s tests -v
python run.py --config configs/syntheticsight.gradcam.example.json
python run.py --config configs/univfd.ig.example.json
python run.py --config configs/syntheticsight.lime.example.json
```

範例預設使用 smoke 清單與 CPU。正式執行可複製設定為 `*.local.json`，指定清單、裝置與輸出資料夾。CLI 會寫出 `heatmap_index.csv`、`xai_settings.json`、`run_info.json` 和影像產物。[第二階段工作計畫](PHASE2_PLAN.md) · [共用契約](../INTERFACE_CONTRACT.md)

索引內的 `artifact_path` 相對於正式案例輸出資料夾 `stage2-formal-xai-2302/`。本報告收錄代表案例的縮圖比較。完整原圖、疊圖、逐像素陣列和 pilot SQLite 由團隊共用空間交接。正式案例依 [140k 稽核](../data_prep/audit/140k_overlap_v2/README.md) 篩選，FFHQ 未覆蓋的身分重疊、UnivFD 的 CLIP 預訓練重疊仍無法完整核實。

## 待完成｜與湘晴的正式擾動結果交叉驗證

本版尚未接入湘晴（HSIANG）的正式 `perturbations.csv`。取得後，會先用 `sample_id`、`model` 和 `threshold_id` 對接 7 個正式案例，再按 `perturbation_id` 與 `region` 檢查各區域擾動。比較熱圖集中的區域和實際的判假分數變化（`score_modified - score_original`）。有同面積隨機對照的條件會一併比較，也會檢查原本的真假判定是否翻轉。ROI 定位失敗的樣本保留失敗標記，缺值照契約處理。

目前的 32×32 熱區模糊結果可以支持個別案例的探索性判讀。指定區域擾動是否支持這些觀察，留待正式結果補驗。 [共用契約的逐圖結果格式](../INTERFACE_CONTRACT.md#逐圖結果)
