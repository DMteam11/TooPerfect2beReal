"""YUZI 第二階段：頭部姿勢檢查（對稱度分析的干擾因素）。

使用 HSIANG 共用 ROI 工具（roi_v1）的 68 點 landmarks，所以定位成功／失敗與特徵表一致。

    python -m experiments.features.pose --limit 20       # 先試 20 張
    python -m experiments.features.pose                  # 正式 test 2500 張，CPU 約 30 分鐘

輸出（results/pose_test/）
    pose.csv          每張圖一列：roi_failed、yaw_ratio、yaw_dev、roll_deg、pose_ok_10/15/20
    pose_summary.md   各 subset 的姿勢分布、同來源 real vs fake 檢定（三個門檻）
    run_info.json

定義
    yaw_ratio = |鼻尖(30) − 左下顎(0)| / (|鼻尖 − 左下顎| + |鼻尖 − 右下顎(16)|)，正臉 ≈ 0.5
    yaw_dev   = |yaw_ratio − 0.5|，越大代表頭轉得越多
    roll_deg  = 兩眼中心連線的傾斜角度
    pose_ok_T = yaw_dev ≤ T/100 且 |roll_deg| ≤ 15（T = 10、15、20）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

if TYPE_CHECKING:
    import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUBSETS = ("ffhq", "stylegan", "wiki", "text2img", "inpainting")
WITHIN = (("ffhq", "stylegan"), ("wiki", "text2img"), ("wiki", "inpainting"))
THRESHOLDS = (10, 15, 20)
ROLL_MAX = 15.0


def pose_from_landmarks(lm: np.ndarray) -> dict:
    dl = np.linalg.norm(lm[30] - lm[0])
    dr = np.linalg.norm(lm[30] - lm[16])
    yaw = dl / (dl + dr)
    le, re = lm[36:42].mean(0), lm[42:48].mean(0)
    roll = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
    out = dict(yaw_ratio=yaw, yaw_dev=abs(yaw - 0.5), roll_deg=roll)
    for t in THRESHOLDS:
        out[f"pose_ok_{t}"] = int(abs(yaw - 0.5) <= t / 100 and abs(roll) <= ROLL_MAX)
    return out


def compute(man: pd.DataFrame, limit: int | None, base: Path) -> pd.DataFrame:
    import pandas as pd

    from data.manifest import load_rgb_image
    from experiments.occlusion.roi import detect_face, load_config

    cfg = load_config()
    rows, t0 = [], time.monotonic()
    todo = man if limit is None else man.groupby("subset", group_keys=False).head(limit)
    for k, r in enumerate(todo.itertuples(), start=1):
        lm, n_faces, _, reason = detect_face(load_rgb_image(base / r.path), cfg)
        row = dict(sample_id=r.sample_id, roi_failed=int(lm is None), failure_reason=reason or "", n_faces=n_faces)
        if lm is not None:
            row.update(pose_from_landmarks(lm))
        rows.append(row)
        if k % 50 == 0 or k == len(todo):
            el = time.monotonic() - t0
            print(f"{k}/{len(todo)}  預估剩餘 {el / k * (len(todo) - k) / 60:.1f} 分鐘", flush=True)
    return pd.DataFrame(rows)


def cliffs(x, y):
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def summarise(pose: pd.DataFrame, man: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    import pandas as pd

    df = man[["sample_id", "subset"]].merge(pose, on="sample_id")
    ok = df[df.roi_failed == 0]
    by = []
    for s in SUBSETS:
        g = ok[ok.subset == s]
        if not len(g):
            continue
        row = dict(subset=s, n=len(g), yaw_dev_median=g.yaw_dev.median(), yaw_ratio_std=g.yaw_ratio.std(),
                   abs_roll_median=g.roll_deg.abs().median())
        row.update({f"pose_ok_{t}_rate": g[f"pose_ok_{t}"].mean() for t in THRESHOLDS})
        by.append(row)
    tests = []
    for a, b in WITHIN:
        ga, gb = ok[ok.subset == a], ok[ok.subset == b]
        if len(ga) < 2 or len(gb) < 2:
            continue
        row = dict(comparison=f"{a} vs {b}", n_real=len(ga), n_fake=len(gb),
                   yaw_dev_mwu_p=stats.mannwhitneyu(gb.yaw_dev, ga.yaw_dev, alternative="two-sided").pvalue,
                   yaw_dev_cliffs_delta_fake_vs_real=cliffs(gb.yaw_dev, ga.yaw_dev),
                   abs_roll_mwu_p=stats.mannwhitneyu(gb.roll_deg.abs(), ga.roll_deg.abs(), alternative="two-sided").pvalue,
                   abs_roll_cliffs_delta_fake_vs_real=cliffs(gb.roll_deg.abs(), ga.roll_deg.abs()))
        for t in THRESHOLDS:
            c = f"pose_ok_{t}"
            table = [[int(ga[c].sum()), int((1 - ga[c]).sum())], [int(gb[c].sum()), int((1 - gb[c]).sum())]]
            row[f"{c}_real"] = ga[c].mean()
            row[f"{c}_fake"] = gb[c].mean()
            row[f"{c}_fisher_p"] = stats.fisher_exact(table)[1]
        tests.append(row)
    return pd.DataFrame(by), pd.DataFrame(tests)


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/test_manifest.csv")
    ap.add_argument("--out", default="results/pose_test")
    ap.add_argument("--limit", type=int, default=None, help="每個 subset 只跑前 N 張（試跑用）")
    ap.add_argument("--reuse", action="store_true", help="不重新偵測，直接用已存在的 pose.csv 重做統計")
    args = ap.parse_args()
    man = pd.read_csv(ROOT / args.manifest, keep_default_na=False)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.reuse:
        pose = pd.read_csv(out / "pose.csv")
    else:
        pose = compute(man, args.limit, (ROOT / args.manifest).parent)
        pose.to_csv(out / "pose.csv", index=False)

    by, tests = summarise(pose, man)
    lines = ["# 頭部姿勢（正式 test）", "",
             "yaw_dev = |yaw_ratio − 0.5|，越大頭轉越多；pose_ok_T：yaw_dev ≤ T/100 且 |roll| ≤ 15°。", "",
             "## 各組分布", "", by.round(3).to_markdown(index=False), "",
             "## 同來源 real vs fake", "",
             "Cliff's δ > 0 代表假圖的頭轉得較多（或較傾斜）。", "",
             tests.round(4).to_markdown(index=False), ""]
    (out / "pose_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(dict(
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"), manifest=args.manifest,
        manifest_sha256=hashlib.sha256((ROOT / args.manifest).read_bytes()).hexdigest(),
        roi_tool="experiments/occlusion/roi.py (roi_v1)", limit=args.limit,
        yaw="nose tip 30 vs jaw 0/16 distance ratio", roll="eye-centre line angle",
        thresholds=list(THRESHOLDS), roll_max=ROLL_MAX), indent=2, ensure_ascii=False))
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
