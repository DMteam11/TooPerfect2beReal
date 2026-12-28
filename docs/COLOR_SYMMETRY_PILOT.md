# 顏色和對稱 TCAV Pilot

只使用 Pilot。FFHQ、StyleGAN、Wiki、文字生圖、局部重繪各取 24 張訓練、8 張留出，共 160 張。120 張訓練圖分屬 93 組，40 張留出圖分屬 27 組。兩側以身分、DFF 配對 ID 或近重複 pHash 拆開。先前看過分數的 10 張及其群組均排除。

顏色以 Lab a*、b* 的區內變異作操作，皮膚和臉外區域的有效面積和改色量配對。輕、強兩級的參數為 0.4、0.8。對稱以相反方向的五官位移訓練主 CAV。等幅變形對照將位移向量旋轉 90 度，保留位移量，並讓目標定位點維持原本的不對稱度。

40 張留出圖的皮膚和背景色度離散程度均隨強度依序下降。40 張留出圖重新偵測五官後，34 張有預期的幾何順序。等幅對照的正規化對稱度中位變化約 0.0002。

CNNDetection 用 layer2，SyntheticSight 用 layer3，UnivFD 用 CLIP block17 的 patch 平均與 CLS。CAV 使用成對版本的標準化特徵與 L2 正則的 logistic regression。以 30 次群組重抽樣衡量方向穩定性。TCAV 是留出原圖上，往概念方向移動時 fake logit 的方向導數為正的比率。

主分析各做 299 次群組內成對標籤置換、199 條隨機單位方向。Holm 校正在 12 個主要比較內，對正向比例和平均導數各自計算。其餘三個變形方向是診斷對照，各置換 99 次。

| 模型與層 | 概念 | 重抽樣 cosine 中位／第 5 百分位 | 留出平衡正確率 | 留出投影順序 | TCAV 正向 | 正向比例校正 p | 平均導數校正 p |
|---|---|---:|---:|---:|---:|---:|---:|
| CNNDetection layer2 | 皮膚色度 | 0.734／0.581 | 66.2% | 40/40 | 10/40 | 1.000 | 1.000 |
| CNNDetection layer2 | 背景色度 | 0.786／0.665 | 61.3% | 35/40 | 40/40 | 1.000 | 1.000 |
| CNNDetection layer2 | 對稱（更不對稱 → 更對稱） | 0.710／0.593 | 50.0% | 5/40 | 26/40 | 1.000 | 1.000 |
| CNNDetection layer2 | 原圖 → 更對稱 | 0.761／0.635 | 56.2% | 0/40 | 5/40 | — | — |
| CNNDetection layer2 | 原圖 → 更不對稱 | 0.739／0.558 | 57.5% | 0/40 | 5/40 | — | — |
| CNNDetection layer2 | 等幅變形 | 0.775／0.644 | 61.3% | 40/40 | 4/40 | — | — |
| SyntheticSight layer3 | 皮膚色度 | 0.821／0.640 | 71.2% | 40/40 | 18/40 | 1.000 | 1.000 |
| SyntheticSight layer3 | 背景色度 | 0.855／0.223 | 60.0% | 40/40 | 2/40 | 1.000 | 1.000 |
| SyntheticSight layer3 | 對稱（更不對稱 → 更對稱） | 0.791／0.739 | 51.2% | 18/40 | 6/40 | 1.000 | 1.000 |
| SyntheticSight layer3 | 原圖 → 更對稱 | 0.777／0.712 | 57.5% | 0/40 | 4/40 | — | — |
| SyntheticSight layer3 | 原圖 → 更不對稱 | 0.786／0.709 | 60.0% | 0/40 | 5/40 | — | — |
| SyntheticSight layer3 | 等幅變形 | 0.794／0.691 | 66.2% | 40/40 | 3/40 | — | — |
| UnivFD block17_patch | 皮膚色度 | 0.897／0.852 | 76.2% | 38/40 | 31/40 | 1.000 | 1.000 |
| UnivFD block17_patch | 背景色度 | 0.853／0.815 | 58.8% | 37/40 | 27/40 | 1.000 | 1.000 |
| UnivFD block17_patch | 對稱（更不對稱 → 更對稱） | 0.810／0.748 | 53.8% | 21/40 | 25/40 | 1.000 | 1.000 |
| UnivFD block17_patch | 原圖 → 更對稱 | 0.899／0.868 | 71.2% | 0/40 | 34/40 | — | — |
| UnivFD block17_patch | 原圖 → 更不對稱 | 0.897／0.853 | 70.0% | 0/40 | 29/40 | — | — |
| UnivFD block17_patch | 等幅變形 | 0.890／0.843 | 62.5% | 40/40 | 38/40 | — | — |
| UnivFD block17_cls | 皮膚色度 | 0.899／0.873 | 90.0% | 40/40 | 39/40 | 0.480 | 1.000 |
| UnivFD block17_cls | 背景色度 | 0.846／0.801 | 72.5% | 36/40 | 34/40 | 1.000 | 1.000 |
| UnivFD block17_cls | 對稱（更不對稱 → 更對稱） | 0.799／0.759 | 51.2% | 11/40 | 26/40 | 1.000 | 1.000 |
| UnivFD block17_cls | 原圖 → 更對稱 | 0.881／0.829 | 72.5% | 0/40 | 31/40 | — | — |
| UnivFD block17_cls | 原圖 → 更不對稱 | 0.879／0.826 | 78.8% | 0/40 | 28/40 | — | — |
| UnivFD block17_cls | 等幅變形 | 0.870／0.813 | 76.2% | 40/40 | 28/40 | — | — |

顏色的順序為原圖 < 輕 < 強。對稱主方向的順序為更不對稱 < 原圖 < 更對稱。等幅變形只有原圖、改圖兩級。

| 模型與層 | 方向 | 對照方向 | cosine |
|---|---|---|---:|
| CNNDetection layer2 | 皮膚色度 | 背景色度 | +0.032 |
| CNNDetection layer2 | 對稱（更不對稱 → 更對稱） | 等幅變形 | +0.168 |
| CNNDetection layer2 | 原圖 → 更對稱 | 原圖 → 更不對稱 | +0.836 |
| CNNDetection layer2 | 原圖 → 更對稱 | 等幅變形 | +0.877 |
| CNNDetection layer2 | 原圖 → 更不對稱 | 等幅變形 | +0.845 |
| SyntheticSight layer3 | 皮膚色度 | 背景色度 | +0.145 |
| SyntheticSight layer3 | 對稱（更不對稱 → 更對稱） | 等幅變形 | -0.068 |
| SyntheticSight layer3 | 原圖 → 更對稱 | 原圖 → 更不對稱 | +0.721 |
| SyntheticSight layer3 | 原圖 → 更對稱 | 等幅變形 | +0.765 |
| SyntheticSight layer3 | 原圖 → 更不對稱 | 等幅變形 | +0.752 |
| UnivFD block17_patch | 皮膚色度 | 背景色度 | +0.062 |
| UnivFD block17_patch | 對稱（更不對稱 → 更對稱） | 等幅變形 | -0.026 |
| UnivFD block17_patch | 原圖 → 更對稱 | 原圖 → 更不對稱 | +0.807 |
| UnivFD block17_patch | 原圖 → 更對稱 | 等幅變形 | +0.837 |
| UnivFD block17_patch | 原圖 → 更不對稱 | 等幅變形 | +0.804 |
| UnivFD block17_cls | 皮膚色度 | 背景色度 | +0.333 |
| UnivFD block17_cls | 對稱（更不對稱 → 更對稱） | 等幅變形 | -0.007 |
| UnivFD block17_cls | 原圖 → 更對稱 | 原圖 → 更不對稱 | +0.905 |
| UnivFD block17_cls | 原圖 → 更對稱 | 等幅變形 | +0.901 |
| UnivFD block17_cls | 原圖 → 更不對稱 | 等幅變形 | +0.883 |

| 模型與層 | 皮膚 CAV 的皮膚強版／背景強版投影中位變化 | 對稱 CAV 的更對稱／更不對稱／等幅變形投影中位變化 |
|---|---:|---:|
| CNNDetection layer2 | +0.00699／-0.0006108 | -0.0001657／-0.0001232／-3.832e-05 |
| SyntheticSight layer3 | +0.1576／-0.007948 | +0.003376／-0.007724／+0.002957 |
| UnivFD block17_patch | +0.23／+0.002845 | +0.002404／-0.0221／+0.0004607 |
| UnivFD block17_cls | +0.3885／+0.08005 | -0.003189／-0.01786／+0.002576 |

| 模型與層 | 只看重新定位確認更對稱與更不對稱都達標的 34 張，CAV 投影符合預期順序 |
|---|---:|
| CNNDetection layer2 | 4/34 |
| SyntheticSight layer3 | 15/34 |
| UnivFD block17_patch | 20/34 |
| UnivFD block17_cls | 10/34 |

逐張投影以同張原圖為零點。正向比例、平均導數與置換及隨機對照的範圍見 `cav_summary.csv`。

## 驗證資料

[Pilot CAV 結果表](validation/color_tcav/cav_summary.csv)、[方向對照](validation/color_tcav/direction_controls.csv)、[Pilot 樣本及分組](validation/color_tcav/cohort.csv)和[設定](validation/color_tcav/cohort_info.json)已納入版本控制。正式顏色結果與重現方式見[顏色 TCAV 正式測試](COLOR_TCAV_TEST.md)。
