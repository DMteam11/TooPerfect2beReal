# 第二階段 ROI／Mask 交接記錄（roi_v1）

**負責人**：HSIANG
**依據**：`INTERFACE_CONTRACT.md` 第 5 節（ROI 與遮罩）、`docs/PHASE2_PLAN.md` W3 交接第 2 點、分工表 HSIANG 第二階段「共用臉部 ROI／Mask 工具」。
**程式位置**：`experiments/occlusion/roi.py`、`experiments/occlusion/roi_v1.json`
**分支**：`hsiang/occlusion`（本地，尚未推送；推送前會先確認）

## 1. 版本與執行紀錄

| 項目 | 值 |
|---|---|
| ROI 版本 | `roi_v1` |
| 設定檔 SHA-256 | `9a955e3f8c1559481ed6e3bb3e4ff3c3fc743a28561ec3a3bf448e33c491ac02` |
| 程式 commit | `8b8e5f5c5776b3587c2b6997b17ff4163cdeb17f` |
| 清單 | `data/pilot_manifest.csv`，split `pilot`，600 張 |
| 清單 SHA-256 | `e55fa64c5903d6e47969de0e13fdf51cdfe21715b4dec09f8b0e9416c5da8c48` |
| 影像摘要 SHA-256 | `85db5153ab3d7af363e9592b1982b4303c60e50d4825e4d0fab07488415a3d5e`（依 sample_id 排序的影像 SHA-256 串接後再取摘要） |
| 種子規則 | `int(sha256(sample_id + "|" + region)[:8], 16)` |
| 裝置 | CPU |
| face_alignment | 1.5.0 |
| torch | 2.11.0+cu128 |
| 執行紀錄 | `results/roi_v1_pilot_2026-12-01/roi_run.json`（本機，需上傳到小組共用位置） |

## 2. pilot 結果

| 項目 | 數量 |
|---|---|
| 成功 | 588 |
| 失敗（`roi_failed=1`） | 12（2%） |
| 失敗原因 | `out_of_bounds` 11、`no_face` 1 |
| 按來源 | `ffhq` 0／100、`stylegan` 0／200、`wiki` 0／100、`text2img` 1／100、`inpainting` 11／100 |
| 同面積對照失敗 | 0 |

失敗的 12 張 `sample_id`：
`inpainting_c4c0c17802`、`inpainting_6e5b42548a`、`inpainting_0a16c2e2ed`、`inpainting_ea3b6e0d2a`、`inpainting_fedfed3d6c`、`inpainting_4a4f720181`、`inpainting_e6e4e34dd6`、`inpainting_917cb0f3f7`（no_face）、`inpainting_2d6b82441b`、`inpainting_5e278e2ee0`、`inpainting_3ce246e9a2`、`text2img_3e8687e2cc`

**失敗的性質**
- 多數是臉靠近或超出影像邊緣，有一部分被切掉。
- 有 6 張只超出 1–3 像素（`text2img_3e8687e2cc`、`inpainting_0a16c2e2ed`、`inpainting_ea3b6e0d2a`、`inpainting_c4c0c17802`、`inpainting_e6e4e34dd6`、`inpainting_4a4f720181`），這些屬於規則下的失敗，但臉幾乎都在畫面內。
- 1 張（`inpainting_917cb0f3f7`）為側臉，偵測不到臉。

## 2.5 遮罩格式與座標（spec 第 5 節）

- **輸入**：`load_rgb_image(path)` 回傳的 RGB 影像。
- **座標**：與該影像相同的 `H × W` 像素座標，原點在左上角，索引為 `[y, x]`。
- **輸出**：`roi_failed`（0 或 1），以及按區域名稱索引的布林遮罩 `masks[name]`，`dtype=bool`、形狀為 `(H, W)`，`True` 代表該區域內的像素。
- **區域名稱**：`eyes`、`mouth`、`cheeks`、`skin`、`background`，沒有其他鍵。
- **失敗時**：`roi_failed=1`，`masks` 為空。
- **PNG**：spec 允許以單通道 PNG 保存（區域內 255、區域外 0）。`roi.py` 的 `--save-png` 選項可以產生，但只用於目視檢查，不作為交付內容。
- **產生時機**：在各模型裁切或縮放之前產生。

## 3. 我們自己決定的內容（spec 未規定）

1. **關鍵點**：`face_alignment`，CPU，`face_detector="sfd"`，`flip_input=False`，`compile=False`，偵測時大圖縮到最長邊 800，只取最大的臉（與 YUZI 的 `Landmarker` 一致）。
2. **失敗規則**：偵測不到臉、關鍵點不是 68 點、任一關鍵點超出影像（`out_of_bounds`）、68 點外接框較長邊小於 100 像素（`face_too_small`）。`out_of_bounds` 是我們訂的規則，會造成上面提到的 6 張 1–3 像素的失敗；保留此規則是為了交接時保持保守，不產生被切掉一塊的遮罩。
3. **區域**：
   - `eyes`：左眼 36–41、右眼 42–47，各自成多邊形後向外擴 4 像素。
   - `mouth`：外唇 48–59，向外擴 4 像素。
   - `cheeks`：左右各一塊，左側點列 `[2, 3, 4, 5, 48, 31, 39, 40, 41]`，右側 `[14, 13, 12, 11, 54, 35, 42, 47, 46]`，扣掉眼與嘴，並限制在 `skin` 之內。臉頰的形狀是近似的，不是標準定義。
   - `skin`：下巴（0–16）與眉毛（17–26）的凸包，扣掉眼、嘴、鼻、眉。
   - `background`：臉部凸包與眼、嘴以外的部分。
4. **眉毛**：不屬於皮膚，從 `skin` 扣掉。
5. **鼻子**：不是五個共用區域之一，不輸出遮罩。
6. **額頭**：眉毛以上的額頭不在臉部凸包內，因此歸為 `background`。68 點沒有額頭上緣的點，我們沒有推估額頭範圍。
7. **同面積隨機對照**：每個區域平移到影像內，且不與原區域重疊，面積不變。`skin` 與 `background` 面積太大，無法在此條件下平移，因此不產生對照（記錄為「排除」，不是失敗）。
8. **影像來源**：遮罩在清單 `path` 的 256×256 處理後影像上產生，在各模型裁切之前。

## 4. 已知限制

- **側臉與仰臉**：遮罩位置有偏差。團隊目視確認後接受為已知限制。
- **臉頰**：為近似形狀，沒有標準定義，只做到目視上大致位置正確。
- **額頭**：歸為背景，不計入皮膚。
- **失敗的 12 張**：沒有遮罩。其中 6 張只超出 1–3 像素，規則下判失敗，可能是保守的誤判。
- **依賴**：`face_alignment` 目前沒有寫入 `requirements-models.txt`，需要在提交前加入。
- **torch 版本**：本機為 2.11.0+cu128，`requirements-torch.txt` 寫的是 2.15.0。以上記錄的是實際使用的版本。

## 5. 交接給 DA

1. 使用上面的 commit 與 `roi_v1.json`。
2. 用同一份 pilot 清單，執行：
   ```
   python -m experiments.occlusion.roi --config experiments/occlusion/roi_v1.json \
     --manifest data/pilot_manifest.csv --split pilot --out <輸出資料夾>
   ```
3. 比對每個 `sample_id` 的 `roi_failed`，應該與本記錄的 12 張失敗一致。
4. 檢查遮罩的尺寸與座標（與影像相同的 `H×W`）、`cheeks ⊂ skin`、`background` 與其他區域不重疊。
5. 失敗的樣本在 `features.csv` 的特徵欄位留空，保留 `sample_id` 與 `roi_failed=1`。

## 6. 不在本記錄範圍內

- 遮擋與擾動的分數（HSIANG 的後續工作，`experiments/occlusion/run.py`）
- 特徵計算（DA）
- 模型分數（`predictions.csv`）

## 7. 逐圖特徵

`face_features_v1` 使用 `roi_v1` 的 68 點和共用臉部遮罩。用雙眼中心的連線確定左右方向。額頭下緣沿眉毛輪廓上移 0.04 倍眼距，左右各延伸 0.08 倍眼距。上緣採圓弧，中央向上延伸約眼睛到下巴距離的 40%，限制在 0.55 至 0.90 倍眼距之間。

額頭幾何範圍與原 ROI 的背景及 MediaPipe 的 `face-skin` 遮罩取交集。分割在本機執行。用 `forehead_visible_fraction` 記錄取交集後的面積比例，並用 `forehead_valid_pixels` 記錄排除 Laplacian 邊界後的像素數。[MediaPipe SelfieMulticlass 模型](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter#multi-class_selfie_segmentation_model)

| 欄位 | 算法與數值方向 |
| --- | --- |
| `shape_symmetry` | 沿雙眼中點的垂線鏡射 68 點，計算對應點的平均距離，再除以眼距。越低越對稱。 |
| `image_symmetry` | 沿同一軸鏡射灰階影像，在兩側都屬於臉部遮罩的像素上計算 Pearson 相關。越高越對稱。 |
| `proportion_typicality` | 以五個臉部比例的 Mahalanobis 距離衡量。四項以臉頰外側點間距為分母，分子為眼距、鼻樑到下巴的距離、鼻翼寬及嘴寬。第五項為眼睛到嘴部中心距離除以鼻樑到下巴的距離。越低越接近參考分布。預設用 pilot 真人樣本估計均值和正則化共變異矩陣，排除與待評估資料共用的樣本 ID 或影像路徑。 |
| `cheek_laplacian_variance`、`forehead_laplacian_variance` | 在原圖轉成 0–1 灰階後算四鄰域 Laplacian，各區只取四個鄰點都在遮罩內的像素計算變異數。數值越小，局部亮度紋理越平滑。臉頰至少需 16 個有效像素。額頭同時需至少 32 個有效像素，以及幾何範圍有效像素數的 10%。兩區各自判定。 |
| `skin_smoothness` | 臉頰和額頭的 Laplacian variance 按各區有效像素數加權。越低越平滑。 |
| `cheek_lab_std`、`forehead_lab_std` | 分別取臉頰和露出額頭的 CIELAB 三通道標準差之均方根，越低越均勻。額頭沿用有效面積門檻。 |
| `skin_tone_uniformity` | 將兩區 LAB 數值按實際取樣的色彩像素數加權。越低越均勻。 |

兩個皮膚綜合指標只加權有有效數值的區域。額頭不足時保留額頭欄空值，若臉頰有效，綜合指標會使用臉頰值。CSV 另記錄各區加權用的像素數。正面對稱度與比例的解讀會受臉部姿態和 landmarks 定位誤差影響。

ROI 定位失敗時保留 `sample_id`、`roi_failed` 和 `roi_failure_reason`，指標和額頭面積欄留空。跑 demo 前需在專案的環境內安裝分割依賴，並把官方模型下載到 `weights/`。

```bash
python -m pip install -r requirements-features.txt
mkdir -p weights
curl -fL -o weights/selfie_multiclass_256x256.tflite \
  https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite
```

正式清單會輸出 `features.csv` 和 `skin_run.json`。終端機會分別顯示參考集與正式樣本的進度和預估剩餘時間。

```bash
python -m experiments.features.run \
  --manifest data/test_manifest.csv --split test \
  --reference-manifest data/pilot_manifest.csv --reference-split pilot \
  --out results/features_test_v1
```
