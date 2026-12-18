# 辨識 AI 假臉，需要看見完整的臉嗎？

**在 StyleGAN 這組，兩個 CNN 即使看不到正常排列的五官，仍能分辨不少真假圖。** 以 SyntheticSight 為例，把整張圖切成 16 塊再打亂，ROC-AUC 仍有 0.940。另一個實驗也發現，保留 StyleGAN 的臉外區域、換上真人臉時，模型比只保留假臉時更容易分出兩組。

換成文字生圖或局部重繪，結果就不同了。這也是《Too Perfect to Be Real?》最值得討論的地方。**判斷一張圖是否由 AI 生成，和判斷一張臉的五官是否「太完美」，是兩個不同的問題。**

## 先看四個問題

| 實驗 | 怎麼測 | 最值得注意的結果 |
|---|---|---|
| B．臉內外互換 | 分別保留假圖的臉內或臉外區域 | StyleGAN 組的兩個 CNN 都更容易分辨保留假圖臉外區域的版本 |
| C．打亂位置 | 切成方格，隨機重排 | 打亂程度越高，三個模型辨識 StyleGAN 的表現都下降，但下降幅度不同 |
| E．移除頻率 | 去掉細節，或去掉大範圍的明暗變化 | 移除最細的高頻後，UnivFD 辨識文字生圖的 AUC 從 0.798 升至 0.838 |
| D．讀取內部特徵 | 用模型各層的輸出另外訓練分類器 | 兩個 CNN 原本不擅長文字生圖，但從中間層可以讀出區分兩組的資訊 |

**讀圖方式**　本報告比較兩個 ResNet-50 模型 CNNDetection、SyntheticSight，以及使用 CLIP ViT-L/14 的 UnivFD，皆於定版正式測試集 `data/test_manifest.csv`（2,302 張）上評估。三組比較分別是 FFHQ 真人對 StyleGAN、Wiki 真人對文字生圖（Text-to-Image）、Wiki 真人對局部重繪（Inpainting）。

ROC-AUC 衡量一組圖的排序能力。隨機抽一張假圖和一張真圖，模型把假圖排得更高的機率越大，AUC 就越高，平手算一半。0.5 表示接近隨機排序。下文的 0.994 是整組比較的結果，不能解讀為某一張臉有 99.4% 的機率是假的。

## 1．換掉臉和換掉臉外區域，哪個影響更大？

實驗 B 把每張圖分成臉內與臉外兩部分（依全組共用 `roi_v1` 臉部遮罩）。臉外可能包含頭髮、髮際線、衣服和環境，範圍比日常說的「背景」更廣。實驗用相同的拼接方式製作同類對照圖，降低模型只靠接縫辨識的可能性（完整表見 [face_bg_swap_metrics.csv](validation/shortcut_study/face_bg_swap_metrics.csv)）。

### StyleGAN 的結果最明顯

| 模型 | 假臉＋真人圖的臉外區域 | 真人臉＋假圖的臉外區域 |
|---|---:|---:|
| CNNDetection | 0.544 | **0.895** |
| SyntheticSight | 0.729 | **0.994** |
| UnivFD | 0.519 | **0.691** |

每格都是該版本與同樣經過拼接的真人對照組相比的 ROC-AUC。以 CNNDetection 為例，只保留假臉時接近隨機排序，保留假圖的臉外區域時則達到 0.895。這表示**臉外區域本身就保留了很強的辨識線索**。兩欄的差距不能換算成背景對原始預測的貢獻百分比。

### 換成其他生成方式，規律還在嗎？

- **文字生圖**　兩個 CNN 的兩種互換版本都在 0.49–0.52 左右。StyleGAN 組明顯的臉外優勢沒有重現。UnivFD 在兩種互換版本分別為 0.551（只留假臉）與 0.594（只留假圖臉外），皆明顯低於原圖 0.798。
- **局部重繪**　CNNDetection 保留假圖臉外時為 0.712，保留假臉時為 0.557。SyntheticSight 分別為 0.699 和 0.520。UnivFD 的兩者較接近，分別為 0.645 和 0.657。

為什麼連局部重繪的臉外區域都能提供線索？一種可能是重繪範圍超出臉部遮罩，另一種可能是儲存圖片時整張圖都經過重新編碼。要區分這兩種解釋，還要比對實際重繪邊界和臉外像素。

![實驗 B。藍色只保留假臉，紅色只保留假圖的臉外區域，灰色兩者都保留。](figures/shortcut_study/exp_b_face_bg_swap.png)

## 2．五官位置打亂後，還能分辨真假嗎？

實驗 C 把整張圖片切成方格，再隨機重排。4×4 代表 16 塊，16×16 代表 256 塊。這會破壞眼睛、鼻子和嘴巴的相對位置，卻保留每一小塊內的顏色與紋理（完整表見 [patch_fft_metrics.csv](validation/shortcut_study/patch_fft_metrics.csv)）。

| StyleGAN 組 | 原圖 | 4×4 打亂 | 16×16 打亂 |
|---|---:|---:|---:|
| SyntheticSight | 1.000 | **0.940** | 0.648 |
| CNNDetection | 0.922 | **0.824** | 0.581 |
| UnivFD | 0.903 | 0.750 | 0.503 |

**打亂到什麼程度很重要。** 4×4 時，兩個 CNN 都還保有很高的辨識能力。到了 16×16，UnivFD 在 StyleGAN（0.503）與文字生圖（0.495）皆已降至接近隨機水準，SyntheticSight 在 StyleGAN 仍保有 0.648，CNNDetection 則降至 0.581。

在其他生成方式上，UnivFD 在 16×16 打亂後，文字生圖為 0.495，局部重繪仍有 0.712；CNNDetection 在文字生圖則降至 0.278（排序傾向反轉）。即使是同一個模型，位置資訊的重要性也可能隨任務而變。打亂同時會製造新的方格邊界，因此這個實驗無法單獨證明模型只看紋理。

![實驗 C。橫軸越往右，區塊越小。每條線代表一個模型。](figures/shortcut_study/exp_c_patch_shuffling.png)

## 3．去掉最細的影像細節，模型會變差嗎？

實驗 E 用二維傅立葉轉換（2D FFT）調整圖片。低通濾波（Low-pass）保留較大範圍的輪廓和明暗變化，高通濾波（High-pass）則保留較快速的亮度變化，例如邊緣和細節。圖中的 r 是頻譜上到中心的距離（完整表見 [patch_fft_metrics.csv](validation/shortcut_study/patch_fft_metrics.csv)）。

| 模型與任務 | 處理方式 | ROC-AUC |
|---|---|---:|
| UnivFD · 文字生圖 | 原圖 → 低通 r ≤ 64 | **0.798 → 0.838** |
| UnivFD · 局部重繪 | 原圖 → 低通 r ≤ 64 | 0.894 → 0.894 |
| SyntheticSight · StyleGAN | 高通 r ≥ 16 | 0.725 |
| CNNDetection · 局部重繪 | 高通 r ≥ 16 | 0.671 |

最值得注意的是，移除最細的高頻後，UnivFD 在這批文字生圖上的 AUC 反而增加 0.040。這說明在這個濾波設定下，保留所有細節未必更有利。高頻也包含輪廓邊緣，低頻也包含光影，無法直接把頻率分別等同於雜訊和語意。

![實驗 E。上排比較低通濾波，下排比較高通與帶通濾波。](figures/shortcut_study/exp_e_fft_frequency.png)

## 4．原模型分不出來，中間層還有可用資訊嗎？

實驗 D 從兩個角度檢查模型內部。先看每一層的特徵能拿來做什麼，再看不同模型的特徵有多相似（完整表見 [layer_probes.csv](validation/shortcut_study/layer_probes.csv) 與 [cka_matrix.csv](validation/shortcut_study/cka_matrix.csv)）。

### Linear Probe 能從中間層讀出什麼？

保留原模型，取出中間層的數值，另外訓練一個簡單的線性分類器，測試它能否區分 Wiki 真人與文字生圖。

| 模型 | 原模型直接預測 | 中間層特徵＋新分類器 |
|---|---:|---:|
| CNNDetection | 0.519 | 0.984（`layer2`） |
| SyntheticSight | 0.476 | 0.989（`layer3`） |

**資訊能被新分類器讀出，和原模型實際用到這些資訊，是兩件事。** 右欄是另外訓練後的分組五折交叉驗證結果，不能當成原模型直接測試的成績，也無法據此判定最後一層把資訊丟掉了。

值得留意的是，從淺層特徵也能辨別真人圖來自 FFHQ 還是 Wiki（AUC 0.994–1.000），並預測影像清晰度指標（R² 0.951–0.983）。因此，新分類器也可能利用資料來源或畫質差異。要確認它能否跨來源辨識，還需要換資料來源測試。

![實驗 D2。左圖是各層的真假分類能力，右圖是資料來源、姿勢與清晰度。](figures/shortcut_study/exp_d_layer_probes.png)

### CKA 能解釋三個模型為何表現不同嗎？

CKA 衡量兩層特徵對同一批圖片呈現的相似程度。圖中顏色越亮，兩層對圖片之間相似關係的描述越接近。

例如，SyntheticSight 的 `layer2` 與 UnivFD 的 `block05` 為 0.826。CNNDetection 的 `layer4` 與 UnivFD 的最終影像表示為 0.079。這是兩組不同的層配對，不能把差值解讀成資訊流失量。

![實驗 D1。三個模型各層的 Linear CKA 相似度矩陣。](figures/shortcut_study/exp_d_cka_matrix.png)

這些比較顯示模型內部的特徵表示有差異。若要確認 UnivFD 的跨來源表現是否來自凍結 CLIP 骨幹，還需要固定架構和訓練資料，單獨比較凍結與微調的結果。

## 回到《Too Perfect to Be Real?》

羽姿的特徵分析發現，StyleGAN 的五官比例較接近真人平均，局部重繪卻往相反方向偏移。WEI 把九項五官與皮膚特徵合併後，Logistic Regression 在 StyleGAN 的共同有效樣本上只有 0.570 AUC，換用 XGBoost 也僅為 0.618。這說明群體平均有差異，仍可能很難逐張分辨。

這次的互換與打亂實驗補上了另一層證據。**即使換成真人臉，或破壞正常的五官排列，部分模型仍能辨識 StyleGAN 影像。** 這和先前 XAI、遮擋及平滑實驗中觀察到的臉外反應相呼應。至於模型究竟利用髮際線、局部紋理、影像編碼，還是多種線索的組合，這批實驗尚無法分開判定。

---

## 數據與重現程式

- **驗證結果表**：`docs/validation/shortcut_study/`（`face_bg_swap_metrics.csv`、`patch_fft_metrics.csv`、`cka_matrix.csv`、`layer_probes.csv`）
- **圖表**：`docs/figures/shortcut_study/`
- **重現程式**：`experiments/shortcut_study/`（`common.py`、`run_patch_fft.py`、`run_face_bg_swap.py`、`run_cka_probes.py`、`make_figures.py`）
- **說明**：各實驗的對照組與評估流程不同，請在同一實驗、同一生成方式內比較。
