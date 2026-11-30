# 第一階段｜三模型整合

以下命令從專案根目錄執行。使用既有 `.venv`，Apple Silicon 請使用 ARM64 Python。三模型共用 `requirements-models.txt` 的 PyTorch 2.15.0 和 torchvision 0.29.2。UnivFD 的 OpenAI CLIP 固定到原交接紀錄中的 commit。若需要 Notebook，可在同一環境另裝 `requirements-notebook.txt`。

```bash
source .venv/bin/activate
python -m pip install -r requirements-models.txt
python -m pip check
```

以上共用版本已在 ARM64 CPU 完成三模型測試，尚未在 CUDA 上驗證。NVIDIA 環境需依 [PyTorch CUDA 安裝指引](https://pytorch.org/get-started/locally/) 確認 2.15.0／0.29.2 的對應 wheel、Python 版本和驅動支援，再於同一環境重跑三模型驗收；不可只看安裝成功就視為通過。若沿用 HSIANG 原本的 CUDA 12.8 驗證環境，原套件版本及結果記在 [UNIVFD_PHASE1.md](UNIVFD_PHASE1.md)。該環境的版本與本次 ARM64 CPU 整合不同。

## 模型權重

- CNNDetection 使用 `weights/blur_jpg_prob0.5.pth`。下載方式及 SHA-256 見 [CNNDETECTION_PHASE1.md](CNNDETECTION_PHASE1.md)。
- SyntheticSight 執行 `python -m tools.download_syntheticsight`。工具會查核下載的 SHA-256 並寫到 `weights/syntheticsight.pth`。
- UnivFD 把上游指定版本的分類頭放在 `weights/univfd_fc_weights.pth`。首次載入時，OpenAI CLIP 會將 ViT-L/14 下載至 `~/.cache/clip` 並核對雜湊。分類頭與 backbone 的 SHA-256 見 [UNIVFD_PHASE1.md](UNIVFD_PHASE1.md)。[官方分類頭](https://github.com/WisconsinAIVision/UniversalFakeDetect/blob/030495aea3300a8b54c0ec37ec7fe1dd7e63c619/pretrained_weights/fc_weights.pth)

## 共同測試

三份 `*.interface.json` 共用由專案產生的四張人工圖與同一個切分。每個模型各寫自己的輸出目錄。這組資料用於檢查讀圖、分數、梯度和 CSV 欄位。

```bash
python examples/make_demo_data.py
python -m unittest discover -s tests -v
for model in cnndetection syntheticsight univfd; do
  config="configs/${model}.interface.json"
  python run.py --config "$config" --check-interface &&
  python run.py --config "$config" || break
done
```

2026-11-29 在 ARM64 CPU、Python 3.11.15、PyTorch 2.15.0、torchvision 0.29.2 上，三個模型均使用官方權重通過 `--check-interface`。每個模型各輸出四筆預測，CSV 欄位、`sample_id` 與標籤一致。五項 `unittest` 全數通過。

## YUZI 共用清單驗收與 pilot

使用 YUZI 的 `data/smoke_manifest.csv`（10 張，`split=pilot`）在 ARM64 CPU 完成三模型驗收。每個模型均通過真、假圖的分數、單張及批次輸出、輸入及中間層梯度檢查。三份逐圖輸出各含 10 個唯一樣本，`sample_id`、標籤、來源和欄位一致。這項檢查測試介面，分類表現以下列 pilot 為探索性結果。

三個模型接著使用同一份 `data/pilot_manifest.csv` 和 `split=pilot`，各輸出 600 筆唯一預測。清單 SHA-256 為 `e55fa64c5903d6e47969de0e13fdf51cdfe21715b4dec09f8b0e9416c5da8c48`。各模型預測的樣本編號與標籤相同，權重及前處理記載於各自 `run_info.json`。執行環境為 ARM64 CPU、Python 3.11.15、PyTorch 2.15.0；原始 pilot 執行未記錄耗時。

![Pilot 分組 ROC-AUC 與官方／Youden 候選門檻的召回率和真人誤判率](figures/phase1_pilot_analysis.png)

圖左的 140k 包含 100 張 FFHQ 真人與 200 張 StyleGAN 假圖；DFF 包含 100 張 wiki 真人和各 100 張 text2img、inpainting 假圖。兩組 AUC 使用各組真人作對照。圖右使用全部 400 假／200 真，斜線柱為真人被判為假圖的比例。圖中的 SyntheticSight 140k AUC 四捨五入為 1.000，實際為 0.99995。

正式 test 已另依 manifest 的 `comparison` 分組計算 ROC-AUC，表格、分析圖及可重算指令見 [正式測試結果](validation/formal_results/README.md)。

### 官方門檻下的 pilot

| 模型 | 門檻 | 判對／總數 | 假圖召回 | 真人判對 | 140k AUC | DFF AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNNDetection | 0.5 | 203/600 | 4/400 | 199/200 | 0.9415 | 0.6534 |
| SyntheticSight | 0.51 | 421/600 | 240/400 | 181/200 | 0.99995 | 0.5504 |
| UnivFD | 0.5 | 341/600 | 145/400 | 196/200 | 0.87915 | 0.8779 |

CNNDetection 雖在 140k 將許多假圖排在真圖之前，但在 0.5 門檻下只判出 4 張假圖；pilot 的 DFF 假圖 200 張皆低於該門檻。SyntheticSight 的 pilot 140k 和 DFF AUC 差異明顯；兩組資料來源不同，不能只憑這組結果判定原因。UnivFD 使用 CPU 逐張推論；本次未記錄耗時，不能比較實際執行速度。

### Pilot Youden 候選門檻

對 600 張 pilot 各模型的分數取最大 `J = TPR - FPR`，等價於最大化平衡準確率。同分時選較高門檻，判假規則為 `score_fake >= threshold`。ROC-AUC 衡量分數排序，不因門檻改變。下表是用來選門檻的同一批 pilot 結果，評估值可能偏樂觀。

| 模型 | 候選門檻（完整精度） | 假圖召回 官方 → 候選 | 真人誤判率 官方 → 候選 | 平衡準確率 官方 → 候選 |
| --- | ---: | ---: | ---: | ---: |
| CNNDetection | `1.4847093554593016e-09` | 1.0% → 77.5% | 0.5% → 23.0% | 50.25% → 77.25% |
| SyntheticSight | `0.10341185331344604` | 60.0% → 66.0% | 9.5% → 13.5% | 75.25% → 76.25% |
| UnivFD | `0.014538735151290894` | 36.25% → 87.25% | 2.0% → 28.5% | 67.125% → 79.375% |

候選門檻只是 pilot 分析，尚未改動模型門檻或 `predicted_label`。正式 test 若採用此方案，應先固定選擇規則、權重和前處理，並和官方門檻結果並列。保持完整精度，尤其 CNNDetection 的候選值很小。正式指標、分組評估與信賴區間由 YUZI 使用獨立 test 分數計算。

Pilot 的 140k 圖來自原始 `valid`，SyntheticSight 曾使用此切分選擇模型與門檻，因此其 140k pilot 與整體候選門檻可能偏樂觀。正式清單使用原始 `test`，與 SyntheticSight 實際訓練／驗證影像的逐張重疊仍待 WEI／YUZI 核對。UnivFD 的 CLIP 預訓練資料重疊無法核實。DFF 的 text2img 與 inpainting 需分開評估，並各自搭配 wiki 真人。

### CNNDetection 低分核對

使用官方 ResNet 實作及同一份 `blur_jpg_prob0.5.pth`，在 pilot 的五個子集各取前 20 張，共 100 張。官方分數、adapter 分數與既有 pilot CSV 的分數逐張一致。這 100 張的 PNG 處理版和對應 JPEG90 版，在 0.5 門檻下皆判為真人；這不等於完整 pilot 的結果，也不能排除裁切、原始 JPEG 或其他來源差異造成的影響。官方模型以 LSUN 真圖與 ProGAN 生成圖訓練，官方亦指出輸出未經校準。[官方程式及評估](https://github.com/PeterWang512/CNNDetection)

原始 `results/pilot_*/predictions.csv`、各 `run_info.json` 及 `results/pilot_thresholds_youden.json` 在本機，`results/` 不隨 Git 提交。若要讓 YUZI 重現或分析，需另行分享這些檔案；每次重跑前應保留舊輸出，避免被覆寫。

## 工具

| 指令 | 用途 |
| --- | --- |
| `python -m tools.download_syntheticsight` | 下載並驗證官方權重。 |
| `python -m tools.verify_syntheticsight_upstream --help` | 和固定版本的上游程式比對分數。 |
| `python -m tools.audit_140k_overlap --help` | 查核 140k 評估資料與提供的訓練／驗證參考影像是否完全重複。 |

上游比對和資料稽核的完整用法見 [WEI_PHASE1.md](WEI_PHASE1.md)。
