"""把本實驗的結果和組員的數字交叉核對（需先 git fetch）。

- WEI：`hsiang_cohort_2302_summary.csv`，逐列比對翻轉張數、delta 與遮擋配對差。
- DA：`TCAV_TEST.md` 的 CNNDetection 平滑表（數字抄自文件；DA 的樣本少 1 張，只要求接近）。

用法（專案根目錄）：
    python -m experiments.occlusion.cross_check
"""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from experiments.occlusion import analyze
from experiments.occlusion.stats import logit

WEI_REF = "origin/wei/phase2-xai"
WEI_PATH = "docs/validation/xai/hsiang_cohort_2302_summary.csv"
DA_REF = "origin/da/tcav"
# 擾動 ID → (logit 上升比例, logit 平均變化)
DA_VALUES = {
    "skin|real|frequency|strong": (0.9573, 3.079),
    "background|ctl|frequency|strong": (0.7801, 1.845),
    "skin|real|bilateral|strong": (0.9536, 2.718),
    "background|ctl|bilateral|strong": (0.8237, 1.848),
}
SLICES = {
    "all": lambda m: m["sample_id"],
    "label=0": lambda m: m.loc[m["label"] == 0, "sample_id"],
    "label=1": lambda m: m.loc[m["label"] == 1, "sample_id"],
    "comp=GAN": lambda m: m.loc[m["group"].isin(["ffhq", "stylegan"]), "sample_id"],
    "comp=DFF": lambda m: m.loc[m["group"].isin(["wiki", "text2img", "inpainting"]), "sample_id"],
}


def check_wei(results: pd.DataFrame, manifest: pd.DataFrame, wei: pd.DataFrame) -> pd.DataFrame:
    """回傳每個欄位比對的列數與最大絕對差。翻轉以 pilot_youden 門檻計算。"""
    mine = []
    for name, select in SLICES.items():
        part = results[(results["threshold_id"] == "pilot_youden") & results["sample_id"].isin(select(manifest))
                       & results["score_modified"].notna()]
        for (model, pid), g in part.groupby(["model", "perturbation_id"]):
            fake = g["score_original"] >= g["threshold"]
            flipped = g["label_flipped"] == 1
            row = {"slice": name, "model": model, "perturbation_id": pid, "n_valid": len(g),
                   "mean_delta_score": g["delta_score"].mean(), "median_delta_score": g["delta_score"].median(),
                   "flip_count": int(flipped.sum()), "flip_rate": flipped.mean(),
                   "flip_fake_to_real": int((flipped & fake).sum()),
                   "flip_real_to_fake": int((flipped & ~fake).sum())}
            region, kind, method, strength = pid.split("|")
            if method == "occlude" and kind == "real":
                ctl = part[(part["model"] == model) & (part["perturbation_id"] == f"{region}|ctl|{method}|{strength}")]
                both = g.set_index("sample_id")["delta_score"] - ctl.set_index("sample_id")["delta_score"]
                both = both.dropna()
                if len(both):
                    row.update(paired_ctl_n=len(both), mean_real_minus_ctl=both.mean(),
                               median_real_minus_ctl=both.median(),
                               frac_real_drops_more_than_ctl=(both < 0).mean())
            row.setdefault("paired_ctl_n", 0)  # WEI 的表對沒有配對的列填 0
            mine.append(row)
    keys = ["slice", "model", "perturbation_id"]
    merged = wei.merge(pd.DataFrame(mine), on=keys, how="left", suffixes=("_wei", "_mine"))
    rows = []
    for column in [c[:-4] for c in merged.columns if c.endswith("_wei")]:
        a, b = merged[f"{column}_wei"], merged[f"{column}_mine"]
        both = a.notna() & b.notna()
        if not pd.api.types.is_numeric_dtype(a):
            continue
        rows.append({"column": column, "n_compared": int(both.sum()),
                     "n_only_wei": int((a.notna() & b.isna()).sum()),
                     "n_only_mine": int((b.notna() & a.isna()).sum()),
                     "max_abs_diff": float((a[both] - b[both]).abs().max())})
    return pd.DataFrame(rows)


def check_da(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, (rise, mean) in DA_VALUES.items():
        g = scores[(scores["model"] == "cnndetection") & (scores["perturbation_id"] == pid)
                   & scores["score_modified"].notna()]
        delta = logit(g["score_modified"]) - logit(g["score_original"])
        rows.append({"perturbation_id": pid, "n_mine": len(g), "rise_fraction_mine": float(np.mean(delta > 0)),
                     "rise_fraction_da": rise, "mean_logit_delta_mine": float(delta.mean()),
                     "mean_logit_delta_da": mean})
    return pd.DataFrame(rows)


def main() -> None:
    results = analyze.load_results(analyze.DEFAULT_INPUT)
    manifest = analyze.load_groups(analyze.DEFAULT_MANIFEST)
    analyze.check_results(results, manifest)
    wei = pd.read_csv(io.StringIO(analyze._git("show", f"{WEI_REF}:{WEI_PATH}")))
    wei_table = check_wei(results, manifest, wei)
    da_table = check_da(analyze.score_table(results, manifest))
    out = analyze.DEFAULT_OUT
    wei_table.to_csv(out / "cross_check_wei.csv", index=False)
    da_table.to_csv(out / "cross_check_da.csv", index=False)
    refs = {name: analyze._git("rev-parse", ref) for name, ref in (("wei", WEI_REF), ("da", DA_REF))}
    (out / "cross_check_refs.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")
    print(f"WEI 摘要 {len(wei)} 列：")
    print(wei_table.to_string(index=False))
    print(da_table.to_string(index=False))


if __name__ == "__main__":
    main()
