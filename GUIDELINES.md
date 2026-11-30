# 專案使用指南

這份指南說明怎麼準備環境、跑示範和執行正式模型。分工與交付順序見 [第二階段工作計畫](docs/PHASE2_PLAN.md)，共用資料與模型介面見 [Interface Contract](INTERFACE_CONTRACT.md)。

## 1. 跑一次示範

以下命令從本 Git repo 根目錄執行，也就是有 `run.py` 的 `project/`：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/make_demo_data.py
python run.py --config configs/demo.json --check-interface
python run.py --config configs/demo.json
```

若已有虛擬環境，直接啟用即可。Demo 使用四張合成示範圖和亮度分數，只供檢查路徑、讀圖及結果輸出。驗收模式會印出檢查結果。正式執行模式會在 `results/demo_performance/` 產生 `predictions.csv`、`summary.json` 與 `run_info.json`。同一輸出位置再次執行會覆寫結果。

## 2. 準備三模型與共用資料

先啟用自己的虛擬環境。macOS／Linux 可用 `source .venv/bin/activate`，Windows PowerShell 可用 `.venv\Scripts\Activate.ps1`。三模型已接入共用入口，依賴與官方權重位置見 [整合報告](docs/PHASE1_INTEGRATION.md#模型權重)。這套共用依賴已通過 ARM64 CPU 驗收，CUDA 環境需要用實際 GPU 重跑三模型小樣本。

```bash
python -m pip install -r requirements-models.txt
python -m pip check
```

將小組共用的影像包解壓到 `data/images/`，權重放在 `weights/`。清單已在 Git 裡。正式清單與 JPEG90 對照版的用法見 [YUZI 資料說明](data_prep/README.md)。

| 用途 | 設定與輸入 |
| --- | --- |
| 人工圖介面驗收 | 先執行 `python examples/make_demo_data.py`，再用 `configs/<model>.interface.json`。 |
| 共用人臉 smoke | 複製 `configs/<model>.example.json` 成 `configs/<model>.smoke.local.json`，將 `manifest` 改成 `data/smoke_manifest.csv`，保留 `split=pilot`，另設輸出目錄。 |
| 600 張 pilot | 使用 `configs/<model>.example.json` 為起點，指向 `data/pilot_manifest.csv`，使用 `split=pilot`。 |
| 正式測試 | 使用 `configs/<model>.formal.example.json`，指向同一份定版測試清單並保留 `split=test`。 |

`<model>` 可填 `cnndetection`、`syntheticsight` 或 `univfd`。以 CNNDetection 的人臉 smoke 為例，編輯設定後先驗收介面，再確認能寫出逐圖分數。

```bash
python run.py --config configs/cnndetection.smoke.local.json --check-interface
python run.py --config configs/cnndetection.smoke.local.json
```

每個模型各用一份 `*.local.json`。正式推論時，將三份正式範本複製成 `<model>.formal.local.json`，依已驗證的環境設定 `device`，並把 `output_dir` 設為同一次實驗下不同的目錄，例如 `results/<run_id>/<model>/`。正式範本預設 CPU。三份設定編輯好後，各用 `python run.py --config configs/<model>.formal.local.json` 執行一次。

## 3. Notebook 和第二階段工作區

使用 notebook 時，從同一個虛擬環境執行：

```bash
python -m pip install -r requirements-notebook.txt
python -m notebook notebooks
```

先開 `notebooks/00_example.ipynb`。可在各實驗對應的 notebook 目錄探索，需要重跑的程式放進 `experiments/`。各人負責的入口及實作進度見 [第二階段工作計畫](docs/PHASE2_PLAN.md#四人的工作區)。

每次執行保留本機設定、CSV 和執行紀錄。同一輸出目錄重跑會覆寫檔案。`data/images/`、`weights/`、`configs/*.local.json` 和 `results/` 的資料透過小組共用位置交接。跨機器依 `sample_id` 回到自己 checkout 的清單找圖。
