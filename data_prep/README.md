# Data Preparation（YUZI，Phase 1）

依 Team Plan v6.0 與 [INTERFACE_CONTRACT.md](../INTERFACE_CONTRACT.md) §1 準備的共用測試清單。

## 交付內容

| 完成定義 | 位置 |
|---|---|
| 驗收用小清單（真、假圖都有） | `data/smoke_manifest.csv`（split `pilot`，10 張） |
| Pilot 清單 | `data/pilot_manifest.csv`（split `pilot`，600 張） |
| 定版獨立測試清單 | `data/test_manifest.csv`（split `test`，2,302 張） |
| 抽樣 seed | 2026；設定見 `data_prep/audit/run_pilot.json`、`run_formal.json` |
| 重疊稽核表 | [140k 逐張查核與篩選紀錄](audit/140k_overlap_v2/README.md) |
| 格式稽核表 | `data_prep/audit/format_audit_summary.md`、`.csv`；逐檔資料在 `format_audit_images.csv` |
| 排除紀錄 | `data_prep/audit/rejects_pilot.csv`、`rejects_formal.csv`、`manual_exclude.csv` |
| 原圖及對照版本 | 每列都有 `path`（一致處理版）、`path_jpeg90`（壓縮控制版）、`path_orig`（原圖來源） |

影像不放進 git（`/data/images/` 已加入 `.gitignore`），由小組雲端硬碟分享。解壓到 repo 的 `data/images/` 後，三份清單就能直接使用。

## 清單內容

| comparison | source | generator | label | pilot | test |
|---|---|---|---|---|---|
| GAN | `140k`（FFHQ） | 空白 | 0 | 100 | 493 |
| GAN | `140k`（StyleGAN） | `stylegan` | 1 | 200 | 312 |
| DFF | `dff_wiki`（IMDB-WIKI） | 空白 | 0 | 100 | 499 |
| DFF | `dff_text2img` | `sd_text2img` | 1 | 100 | 499 |
| DFF | `dff_inpainting` | `sd_inpainting` | 1 | 100 | 499 |

- **計算分組 AUC 時用 `comparison` 欄位分組**：GAN 組是 FFHQ vs StyleGAN，DFF 組是 wiki vs text2img／inpainting。兩組的真圖來源不同，不要混在一起計算。
- inpainting 只重新生成臉部，背景和原圖相同，結果要和 text2img 分開報告。

除了契約規定的六個欄位，清單還保留以下欄位（`load_manifest` 會忽略多餘欄位）：

| 欄位 | 說明 |
|---|---|
| `path_jpeg90` | 一致處理版統一存成 JPEG q=90 的版本 |
| `subset`, `gen_family`, `comparison`, `real_source` | `ffhq`／`stylegan`／`wiki`／`text2img`／`inpainting`；real／GAN／diffusion；AUC 分組；真圖來源 |
| `pair_id`, `identity_key` | DFF 三元組 ID；人物 ID（用來避免切分外洩） |
| `path_orig`, `native_split` | 原圖路徑（相對於 YUZI 的工作資料夾）；140k 原本的 split |
| `framing`, `face_side_px`, `upscale`, `oob_frac`, `shift_frac`, `shrink`, `n_faces` | 裁切方式（`original`／`matched`）、理想裁切邊長（原圖像素）、放大倍率、理想框超出原圖的比例、為留在原圖內移動的比例、實際邊長／理想邊長、偵測到的臉數 |
| `orig_format`, `orig_mode`, `orig_w`, `orig_h`, `aspect`, `megapixels`, `file_kb`, `bits_per_pixel`, `jpeg_q_est`, `jpeg_subsampling`, `has_exif`, `has_icc`, `colorfulness`, `is_gray` | 原圖的格式與壓縮資訊 |
| `phash`, `seed` | 去重用的 hash、抽樣 seed |

## 設計決策

1. **先切分、再抽樣**：
   - 140k：valid → pilot，test → 正式測試；train 一律不用，因為它是 SyntheticSight 的訓練資料。
   - DFF：依 IMDB-WIKI 檔名開頭的人物 ID，以 seed 雜湊做 50/50 切分。
   - Pilot 與正式測試依上述原始切分抽樣。跨切分近似影像和身分線索的查核範圍見 [140k 稽核紀錄](audit/140k_overlap_v2/README.md)。
2. **DFF 用三元組抽樣**：同一檔名鍵的 wiki、text2img、inpainting 三個版本一起抽，任一張不合格就整組替換。
   - inpainting 和 wiki 是真正的配對：同一張照片，只有臉部重新生成。
   - text2img 只是名義上的配對：人物和構圖都和 wiki 原圖不同。三元組的作用是讓三組張數相同、切分一致。
3. **一致處理版**（`path`）：256×256 RGB PNG。
   - 140k 本來就是 FFHQ 對齊，保持原樣。
   - DFF 依 FFHQ 的臉部位置裁切（雙眼中點、眼嘴距離），不旋轉、不補黑邊，只做一次 Lanczos 縮放。
   - 理想裁切框超出照片時，把框移回照片內，不補黑邊。第一版 pilot 補了黑邊，結果只有 fake 圖出現黑色條紋，已修正。
4. **排除條件**（所有組別相同，紀錄在 `rejects_*.csv`）：
   - 近黑白影像：colorfulness < 5。
   - 偵測不到臉。
   - 臉部裁切邊長 < 100 px。
   - 裁切框需移動超過邊長 10% 才能留在照片內。
   - pHash 近重複。
   - 人工排除：非照片風格的 text2img，例如漫畫、卡通、繪畫、公仔，pilot 3 張、正式 5 張。
5. **Landmarks**：face_alignment 68 點，不做左右翻轉平均。翻轉平均會讓臉看起來比實際更對稱。

## 第一階段抽樣紀錄（原始 2,500 張）

| 組別 | 臉太小 | 黑白 | 太靠邊 | 偵測不到臉 | 人工排除 | 合計 |
|---|---|---|---|---|---|---|
| wiki | 343 | 238 | 67 | 1 | 0 | 649 |
| text2img | 28 | 142 | 364 | 10 | 5 | 549 |
| inpainting | 38 | 2 | 13 | 5 | 0 | 58 |

三元組依 wiki → text2img → inpainting 的順序檢查，前一張失敗就停止。所以後兩組的數字是在前面通過之後才計算的。

共嘗試 1756 組，通過 500 組（約 28.5%）。保留的真實影像偏向高解析度、彩色、臉部清楚的照片；保留的 text2img 偏向取景較寬的生成結果。結論只適用於這類條件良好的影像。

## 第一階段格式稽核（原始清單，每組 500 張）

| | ffhq | stylegan | wiki | text2img | inpainting |
|---|---|---|---|---|---|
| 格式 | JPEG | JPEG | JPEG 98%（PNG 1.8%、GIF 0.2%） | JPEG | JPEG |
| 尺寸 | 256×256 | 256×256 | 中位數 440×523，非正方形 | 512×512 | 512×512 |
| JPEG 品質（中位數） | 95 | 95 | 80（p10–p90：80–94） | 75 | 75 |
| Chroma subsampling | 4:2:0 | 4:2:0 | 4:4:4 41%、4:2:0 39%、4:2:2 7%、其他 12% | 4:2:0 | 4:2:0 |
| EXIF／ICC | 0／0 | 0／0 | 11.6%／41.4% | 0／0 | 0／0 |
| 近黑白（篩選前） | 0% | 0% | 15.0% | 13.8% | 14.4% |
| colorfulness 中位數 | 41.9 | 40.6 | 40.3 | 40.2 | 40.6 |
| bits per pixel | 3.53 | 3.38 | 1.76 | 1.12 | 1.05 |

解讀：

- **GAN 組（FFHQ vs StyleGAN）**：格式、尺寸、壓縮完全相同，沒有格式上的捷徑可走。
- **DFF 組**：wiki 和 SD 原圖都是 JPEG，但差在三點：
  - **尺寸與長寬比**：wiki 大小不一、不是正方形；SD 一律 512×512。一致處理版統一裁成 256×256，這個差異已消除。
  - **EXIF／ICC**：只有 wiki 有。一致處理版只保留像素，這個差異已消除。
  - **壓縮歷史**：品質 80 vs 75 差距不大，但 **chroma subsampling 不同**：SD 原圖全部是 4:2:0，wiki 有 41% 是 4:4:4。4:2:0 在色彩通道留下的區塊痕跡，重新存檔後仍然存在，JPEG90 控制版也無法完全消除。
- **建議的檢查方式**：計算 DFF 組指標時，另外只用 `jpeg_subsampling == "4:2:0"` 的 wiki 圖重算一次 AUC。如果結果明顯不同，代表偵測器有一部分是在利用壓縮差異，而不是生成痕跡。
- 黑白照比例在篩選前三組都約 14～15%，篩選後五組的 colorfulness 分布相近。

## 重現方式

這些 script 在另一個工作資料夾執行，該資料夾裡有 `data/raw`，大約數十 GB。如果在 repo 內執行，把環境變數 `TP2R_WORK` 設成那個資料夾。

```powershell
python data_prep\dff_download.py                     # DFF：wiki、text2img、inpainting
python data_prep\data_audit.py                       # 格式稽核
python data_prep\build_manifest.py --stage pilot     # 約 10 分鐘（CPU）
python data_prep\build_manifest.py --stage formal    # 約 50 分鐘（CPU）
python data_prep\check_manifest.py --stage formal    # 檢查（含與 pilot 的獨立性）
python data_prep\qa_manifest.py --stage formal --review text2img   # 人工檢視 → manual_exclude.csv
python data_prep\export_manifest.py --repo <repo>    # 轉成契約格式並複製影像
```

140k 需要先從 Kaggle 下載到 `data/raw/140k`。以上步驟重現第一階段抽樣。正式評估另依 [140k 稽核紀錄](audit/140k_overlap_v2/README.md) 的逐張決策篩選。
