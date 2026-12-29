"""壓縮強度測試：把 2,302 張正式測試圖以相同方式壓縮後，重新跑三個模型。

真圖與假圖一律做完全相同的處理。壓縮在記憶體中完成，不另外存圖。

壓縮等級（--levels）：
    png        原本的一致處理版（對照組）
    q95 q90 q75 q50 q30   JPEG 品質，色彩取樣 4:2:0（一般相機與社群平台常用）
    q90_444    JPEG 品質 90、色彩取樣 4:4:4，與 Phase 1 的 path_jpeg90 設定相同
    half75     縮成 128×128 → JPEG 75（4:2:0）→ 放大回 256×256，模擬縮圖轉傳

輸出：results/compression/<model>/<level>.csv（sample_id, label, subset, comparison, score_fake）
已存在的檔案會跳過，可中斷後重跑接續。

範例：
    python -m experiments.compression.run --models cnndetection --levels png q90 --limit 20
    python -m experiments.compression.run --verify-jpeg90 --limit 50
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data.manifest import load_rgb_image
from models.registry import create_model

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = {
    "cnndetection": "weights/blur_jpg_prob0.5.pth",
    "syntheticsight": "weights/syntheticsight.pth",
    "univfd": "weights/univfd_fc_weights.pth",
}
LEVELS = ["png", "q95", "q90", "q75", "q50", "q30", "q90_444", "half75"]


def jpeg_roundtrip(img: np.ndarray, quality: int, subsampling: int) -> np.ndarray:
    """subsampling：0 = 4:4:4，2 = 4:2:0。"""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as out:
        return np.asarray(out.convert("RGB"), dtype=np.uint8).copy()


def apply_level(img: np.ndarray, level: str) -> np.ndarray:
    if level == "png":
        return img
    if level == "q90_444":
        return jpeg_roundtrip(img, 90, 0)
    if level == "half75":
        h, w = img.shape[:2]
        small = np.asarray(Image.fromarray(img).resize((w // 2, h // 2), Image.LANCZOS))
        small = jpeg_roundtrip(small, 75, 2)
        return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC), dtype=np.uint8).copy()
    if level.startswith("q"):
        return jpeg_roundtrip(img, int(level[1:]), 2)
    raise ValueError(f"未知等級：{level}")


def load_samples(manifest: Path, limit: int | None) -> pd.DataFrame:
    df = pd.read_csv(manifest)
    if len(df) != 2302:
        print(f"注意：清單有 {len(df)} 列，不是 2,302", flush=True)
    if limit:
        # 每個子集各取前幾張，讓試跑也涵蓋五組
        df = df.groupby("subset", group_keys=False).head(max(1, limit // 5))
    return df


def verify_jpeg90(df: pd.DataFrame, base: Path) -> None:
    """確認記憶體壓縮（q90, 4:4:4）和 Phase 1 存好的 jpeg90 檔逐像素相同。"""
    diffs = []
    for _, r in df.iterrows():
        a = apply_level(load_rgb_image(base / r.path), "q90_444")
        b = load_rgb_image(base / r.path_jpeg90)
        diffs.append(int(np.abs(a.astype(int) - b.astype(int)).max()))
    same = sum(d == 0 for d in diffs)
    print(f"jpeg90 驗證：{same}/{len(diffs)} 張逐像素相同；最大差 {max(diffs)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/test_manifest.csv")
    ap.add_argument("--models", nargs="+", default=list(WEIGHTS), choices=list(WEIGHTS))
    ap.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    ap.add_argument("--out", default="results/compression")
    ap.add_argument("--limit", type=int, help="試跑用：只取約這麼多張")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--verify-jpeg90", action="store_true", help="只做 jpeg90 驗證，不跑模型")
    args = ap.parse_args()

    manifest = ROOT / args.manifest
    base = manifest.parent                    # 清單內的相對路徑以清單所在資料夾為準
    df = load_samples(manifest, args.limit)
    if args.verify_jpeg90:
        verify_jpeg90(df, base)
        return

    out_root = ROOT / args.out
    if args.limit:
        out_root = out_root / f"trial_{args.limit}"
    for name in args.models:
        model = create_model(name, weights_path=ROOT / WEIGHTS[name], device=args.device)
        for level in args.levels:
            out = out_root / name / f"{level}.csv"
            if out.exists():
                print(f"跳過（已存在）：{out}", flush=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            rows, t0 = [], time.monotonic()
            for i, r in enumerate(df.itertuples(index=False), start=1):
                img = apply_level(load_rgb_image(base / r.path), level)
                rows.append(dict(sample_id=r.sample_id, label=r.label, subset=r.subset,
                                 comparison=r.comparison, score_fake=float(model.score_fake(img))))
                if i % 100 == 0 or i == len(df):
                    el = time.monotonic() - t0
                    print(f"{name} {level}: {i}/{len(df)} | 已用 {el:.0f} 秒 | 剩約 {el / i * (len(df) - i):.0f} 秒", flush=True)
            tmp = out.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(out)                  # 跑完才改名，避免中斷時留下半份結果
            print(f"完成：{out}", flush=True)


if __name__ == "__main__":
    main()
