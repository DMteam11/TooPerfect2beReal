# CNNDetection｜第一階段

`blur_jpg_prob0.5.pth` 是 Wang 等人在 CVPR 2020 公開的 CNNDetection 權重。模型是單輸出的 ResNet-50，使用 LSUN 真圖和 ProGAN 生成圖進行二元分類訓練。檔名的 `0.5` 指訓練時高斯模糊與 JPEG 壓縮各自的增強機率。這些增強不套用在推論上。官方 demo 對 logit 套用 sigmoid，分數越高越偏向生成圖，分數本身未經校準。[論文](https://arxiv.org/abs/1912.11035) · [官方程式與訓練設定](https://github.com/PeterWang512/CNNDetection)

本專案沿用官方單圖 demo 的預設。共用讀圖先校正 EXIF 方向並轉成 RGB，adapter 保留原始尺寸，不縮放、不裁切，將像素轉成 `[0, 1]` 的張量後用 ImageNet 的 mean `(0.485, 0.456, 0.406)` 與 std `(0.229, 0.224, 0.225)` 正規化。沿用官方評估的 `0.5` 門檻。剛好等於門檻時，依本專案共用規格判為假圖（`>=`）。[官方前處理](https://github.com/PeterWang512/CNNDetection/blob/master/demo.py) · [官方分類門檻](https://github.com/PeterWang512/CNNDetection/blob/master/demo_dir.py)

模型以 `eval()` 執行。`forward_logits()` 保留運算圖，每張圖輸出一個 fake logit。`layer3`、`layer4` 都可擷取空間特徵和梯度，`layer4` 可先用來試 Grad-CAM。因保留影像尺寸，若要一次對多張圖推論，須將高寬相同的圖組成同一個 batch。目前共用 performance CLI 逐張輸出。

## 安裝與權重

以下命令從 `project/` 執行。請使用裝置原生架構的 Python。Apple Silicon 可用 `python3 -c 'import platform; print(platform.machine())'` 確認結果為 `arm64`。此工作區的 CNNDetection 環境是 `.venv`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cnndetection.txt
mkdir -p weights
curl -fL --retry 2 \
  'https://www.dropbox.com/s/2g2jagq2jn1fd0i/blur_jpg_prob0.5.pth?dl=1' \
  -o weights/blur_jpg_prob0.5.pth
shasum -a 256 weights/blur_jpg_prob0.5.pth
```

本次下載的 SHA-256 為 `3533f3e58a3b82215f21197f2faf4e99b911ec42a4a6e2d7823e04d5f3fd245a`。每次執行也會將實際權重的檔名與 SHA-256 寫進 `run_info.json` 的 `weights_id`。[官方下載腳本](https://github.com/PeterWang512/CNNDetection/blob/master/weights/download_weights.sh)

## 設定與執行

`configs/cnndetection.example.json` 是可提交的範本。複製後依手上的資料調整本機設定。`*.local.json`、權重與輸出均由 Git 忽略。

```bash
cp -n configs/cnndetection.example.json configs/cnndetection.local.json
```

| 設定 | 第一階段用法 |
| --- | --- |
| `experiment`、`model` | 分別填 `performance`、`cnndetection`。 |
| `weights` | `weights/blur_jpg_prob0.5.pth`。 |
| `device` | 先用 `cpu`。有對應環境時可試 `mps` 或 `cuda:0`。 |
| `manifest`、`split` | 指向 YUZI 提供的共用清單，例如 `data/pilot_manifest.csv`，並選 `pilot` 或清單實際使用的切分值。清單須同時含真、假圖。 |
| `output_dir` | 例如 `results/pilot_cnndetection`。不同清單或裝置可用不同資料夾保留結果。 |

設定檔內的相對路徑從 `project/` 起算；CSV 的影像相對路徑則從 CSV 所在資料夾起算。正式格式與欄位見 [Interface Contract](../INTERFACE_CONTRACT.md)。

```bash
python run.py --config configs/cnndetection.local.json --check-interface
python run.py --config configs/cnndetection.local.json
```

第一條命令驗證讀圖、分數、批次輸出、輸入梯度和中間層梯度。第二條命令輸出 `predictions.csv`、`summary.json` 和 `run_info.json`。正式三模型比較應指向同一份清單與切分。

## 驗收紀錄

2026-11-29 在 Apple Silicon CPU 上使用 Python 3.11.15、PyTorch 2.15.0、torchvision 0.29.2。以官方 checkpoint 和官方各一張真、假範例圖執行 `--check-interface`。兩張都通過單張／批次分數一致性、輸入梯度及 `layer3`、`layer4` 梯度檢查。兩張圖的原始分數與使用官方 ResNet 和前處理得到的分數一致。[官方範例圖](https://github.com/PeterWang512/CNNDetection/tree/master/examples)

| 圖片 | Fake score | 以 0.5 判定 |
| --- | ---: | --- |
| `real.png` | 3.0076577 × 10⁻¹² | 真圖 |
| `fake.png` | 0.99864978 | 假圖 |

此工作區可用下列命令重跑，結果在 `results/smoke_cnndetection/`。

```bash
source .venv/bin/activate
python run.py --config configs/cnndetection.smoke.local.json --check-interface
python run.py --config configs/cnndetection.smoke.local.json
```

若從新 checkout 重建同一份小測試，將官方 `real.png`、`fake.png` 放進 `data/cnndetection_smoke/`，在同目錄建立下列 `manifest.csv`。從正式範本複製一份 `configs/cnndetection.smoke.local.json`，將 `manifest` 設為 `data/cnndetection_smoke/manifest.csv`、`split` 設為 `smoke`、`output_dir` 設為 `results/smoke_cnndetection`。

```csv
sample_id,path,label,source,split,generator
upstream_real,real.png,0,cnndetection_examples,smoke,
upstream_fake,fake.png,1,cnndetection_examples,smoke,unknown
```

上述驗收環境的 PyTorch 含 MPS，但沒有可用裝置，因此使用 CPU。YUZI 的共用人臉 smoke 與 600 張 pilot 已另在 ARM64 CPU 完成，結果見 [三模型整合報告](PHASE1_INTEGRATION.md#yuzi-共用清單驗收與-pilot)。
