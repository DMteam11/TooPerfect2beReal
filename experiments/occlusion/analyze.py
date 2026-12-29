"""遮擋與平滑結果的分析：讀檔與檢查，再產生 docs/validation/occlusion/ 的所有表格。

用法（專案根目錄，只需 CPU）：
    python -m experiments.occlusion.analyze

輸入兩個結果檔：主實驗（全部遮擋與 strong 平滑）與強度對照（light、medium 平滑）。

delta 為改後分數減原圖分數，正值代表更像假圖。CNNDetection 的分數多接近 0，另以 logit 尺度計算。
比較分三種，都只用兩邊都有分數的圖：
- 對照比較：部位 − 隨機位置（任意、臉內、臉外），或皮膚平滑 − 背景平滑。
- 位置比較：臉內隨機 − 臉外隨機。
- 填法比較：同一位置的兩種填法相減。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

from experiments.occlusion.perturb import FILLS, OCCLUDE, SMOOTH_METHODS
from experiments.occlusion.stats import bootstrap_mean_median, cluster_draws, holm, interval, logit, weighted_auc

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "formal_occlusion_full" / "perturbations.csv"
STRENGTH_INPUT = ROOT / "results" / "formal_strength_merged" / "perturbations.csv"
DEFAULT_MANIFEST = ROOT / "data" / "test_manifest.csv"
DEFAULT_OUT = ROOT / "docs" / "validation" / "occlusion"
DEFAULT_POSE = ROOT / "docs" / "validation" / "pose" / "pose.csv"

# (source, generator, label) → 分組名稱
GROUPS = {
    ("140k", "", 0): "ffhq",
    ("140k", "stylegan", 1): "stylegan",
    ("dff_wiki", "", 0): "wiki",
    ("dff_text2img", "sd_text2img", 1): "text2img",
    ("dff_inpainting", "sd_inpainting", 1): "inpainting",
}
# (真圖組, 假圖組)
GROUP_PAIRS = (("ffhq", "stylegan"), ("wiki", "text2img"), ("wiki", "inpainting"))
KEY = ["sample_id", "model", "perturbation_id", "threshold_id"]
CELL = ["model", "perturbation_id", "region", "method", "strength"]
CONTRASTS = (("real", "ctl"), ("real", "in"), ("real", "out"), ("in", "out"))
SWEEP_STRENGTHS = ("light", "medium")
LOGIT_MODELS = ("cnndetection",)
N_BOOTSTRAP = 2000
SEED = 2026


# ---------------------------------------------------------------- 讀檔與檢查

def load_results(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={"sample_id": str, "model": str, "perturbation_id": str, "region": str,
               "method": str, "strength": str, "threshold_id": str, "seed": "Int64"},
    )


def load_inputs(paths: list[Path]) -> pd.DataFrame:
    """串接多個結果檔。列鍵重複或組合不完整由 check_results 擋下。"""
    return pd.concat([load_results(p) for p in paths], ignore_index=True)


def load_groups(path: Path) -> pd.DataFrame:
    """回傳 sample_id、label、source、generator、identity_key、group。出現未知組合時中止。"""
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False,
                           usecols=["sample_id", "label", "source", "generator", "identity_key"])
    manifest["label"] = manifest["label"].astype(int)
    if manifest["sample_id"].duplicated().any():
        raise ValueError("manifest 的 sample_id 重複")
    keys = zip(manifest["source"], manifest["generator"], manifest["label"])
    manifest["group"] = [GROUPS.get(k) for k in keys]
    if manifest["group"].isna().any():
        raise ValueError("manifest 含未知的 (source, generator, label) 組合")
    return manifest


def check_results(results: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """檢查列鍵、完整性、分數一致性與翻轉標記；任何一項不符就丟出 ValueError。"""
    problems: list[str] = []

    if results.duplicated(KEY).any():
        problems.append("列鍵重複")
    if set(results["sample_id"]) != set(manifest["sample_id"]):
        problems.append("結果與 manifest 的 sample_id 集合不同")
    sizes = [results[c].nunique() for c in KEY]
    if len(results) != int(np.prod(sizes)):
        problems.append(f"列數 {len(results)} 不等於完整組合 {int(np.prod(sizes))}")

    per_score = results.groupby(KEY[:3], sort=False)[["score_original", "score_modified"]]
    if (per_score.nunique(dropna=False) > 1).any(axis=None):
        problems.append("同一擾動在不同門檻的分數不同")
    original = results.groupby(["sample_id", "model"], sort=False)["score_original"]
    if (original.nunique(dropna=False) > 1).any():
        problems.append("同一圖、同一模型的原圖分數不一致")

    if (results.loc[results["roi_failed"] == 1, "score_modified"].notna()).any():
        problems.append("ROI 失敗列含有分數")

    valid = results["score_modified"].notna()
    if (results["delta_score"].notna() != valid).any() or (results["label_flipped"].notna() != valid).any():
        problems.append("分數、delta、翻轉標記的空白位置不一致")
    v = results[valid]
    if (v["delta_score"] != v["score_modified"] - v["score_original"]).any():
        problems.append("delta_score 與分數不一致")
    flipped = (v["score_original"] >= v["threshold"]) != (v["score_modified"] >= v["threshold"])
    if (v["label_flipped"] != flipped.astype(int)).any():
        problems.append("label_flipped 與門檻判定不一致")
    if (results.groupby(["model", "threshold_id"])["threshold"].nunique() != 1).any():
        problems.append("同一模型與門檻 ID 有多個門檻值")

    if problems:
        raise ValueError("；".join(problems))


def score_table(results: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """每個 (sample, model, perturbation) 一列並併上分組。只供分數統計，不含門檻欄位。"""
    one = results[results["threshold_id"] == results["threshold_id"].iloc[0]]
    one = one.drop(columns=["threshold_id", "threshold", "label_flipped"])
    return one.merge(manifest, on="sample_id", how="left", validate="many_to_one")


def with_overall_groups(table: pd.DataFrame) -> pd.DataFrame:
    """在五個來源分組之外，加上 all（全部）、real（真圖）、fake（假圖）。"""
    truth = np.where(table["label"] == 1, "fake", "real")
    return pd.concat([table, table.assign(group="all"), table.assign(group=truth)], ignore_index=True)


# ---------------------------------------------------------------- 比較的定義

@dataclass(frozen=True)
class Comparison:
    """一項配對比較：first 減 second。"""
    name: str       # 區域，或 skin_vs_background
    contrast: str   # real-ctl、real-in、real-out、in-out；填法比較則為位置（real、ctl、in、out）
    method: str
    strength: str   # 填法比較為「甲-乙」
    first: str      # perturbation_id
    second: str


def control_comparisons(scores: pd.DataFrame) -> list[Comparison]:
    """對照比較與位置比較，只列資料中兩邊都有的項目。"""
    present = set(scores["perturbation_id"])
    items = []
    for method, strength in scores[["method", "strength"]].drop_duplicates().itertuples(index=False):
        if method == OCCLUDE:
            regions = scores.loc[(scores["method"] == method) & (scores["strength"] == strength), "region"].unique()
            items += [Comparison(r, f"{a}-{b}", method, strength,
                                 f"{r}|{a}|{method}|{strength}", f"{r}|{b}|{method}|{strength}")
                      for a, b in CONTRASTS for r in regions]
        elif method in SMOOTH_METHODS:
            items.append(Comparison("skin_vs_background", "real-ctl", method, strength,
                                    f"skin|real|{method}|{strength}", f"background|ctl|{method}|{strength}"))
        else:
            raise ValueError(f"未知的方法 {method!r}")
    return [c for c in items if c.first in present and c.second in present]


def fill_comparisons(scores: pd.DataFrame) -> list[Comparison]:
    """同一區域、同一位置的填法兩兩比較。"""
    present = set(scores["perturbation_id"])
    places = sorted({tuple(p.split("|")[:2]) for p in present if p.split("|")[2] == OCCLUDE})
    items = [Comparison(region, kind, OCCLUDE, f"{a}-{b}",
                        f"{region}|{kind}|{OCCLUDE}|{a}", f"{region}|{kind}|{OCCLUDE}|{b}")
             for region, kind in places for a, b in combinations(FILLS, 2)]
    return [c for c in items if c.first in present and c.second in present]


def gray_and_smoothing(scores: pd.DataFrame, sweep: bool = True) -> pd.DataFrame:
    """灰階遮擋（部位與任意隨機位置）與平滑：分組、正臉、判對／判錯等拆解只看這部分。"""
    kind = scores["perturbation_id"].str.split("|").str[1]
    keep = (scores["method"] != OCCLUDE) | ((scores["strength"] == "127") & kind.isin(["real", "ctl"]))
    return scores[keep & (sweep | ~scores["strength"].isin(SWEEP_STRENGTHS))]


# ---------------------------------------------------------------- 張數與單一擾動

def valid_counts(scores: pd.DataFrame) -> pd.DataFrame:
    """各模型 × 擾動 × 分組的總張數、有效張數與空白原因。"""
    table = with_overall_groups(scores)
    table["valid"] = table["score_modified"].notna()
    table["empty_other"] = ~table["valid"] & (table["roi_failed"] == 0)
    return table.groupby([*CELL, "group"], sort=False).agg(
        n_total=("sample_id", "size"),
        n_valid=("valid", "sum"),
        n_roi_failed=("roi_failed", "sum"),
        n_empty_other=("empty_other", "sum"),
    ).reset_index()


def delta_stats(scores: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> pd.DataFrame:
    """各模型 × 擾動 × 分組的 delta 平均、中位數與 95% CI，以及平均變動幅度（不分升降）。

    同一分組的所有模型與擾動共用同一批重抽結果。
    """
    rows = []
    for group, members in with_overall_groups(scores).groupby("group", sort=False):
        index, counts = cluster_draws(members["identity_key"].to_numpy(), n_boot, seed)
        for cell, part in members.groupby(CELL, sort=False):
            part = part[part["score_modified"].notna()]
            if part.empty:
                continue
            weights = counts[:, part["identity_key"].map(index).to_numpy()]
            measures = {"delta": part["delta_score"].to_numpy(float)}
            if cell[0] in LOGIT_MODELS:
                measures["logit_delta"] = logit(part["score_modified"]) - logit(part["score_original"])
            row = dict(zip(CELL, cell), group=group, n=len(part))
            for name, values in measures.items():
                means, medians = bootstrap_mean_median(values, weights)
                row[f"mean_{name}"] = float(values.mean())
                row[f"mean_{name}_lo"], row[f"mean_{name}_hi"] = interval(means)
                row[f"median_{name}"] = float(np.median(values))
                row[f"median_{name}_lo"], row[f"median_{name}_hi"] = interval(medians)
                row[f"mean_abs_{name}"] = float(np.abs(values).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def flip_rates(results: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """翻轉率。欄名的 real／fake 指模型的判定（score >= threshold 為假），分母是原圖屬於該判定的張數。

    分組若只含真圖或假圖（real、fake 與各來源），就等於 confusion matrix 四格的變化，
    例如 fake 組的 fake_to_real 是 TP→FN，real 組的 real_to_fake 是 TN→FP。
    """
    table = results[results["score_modified"].notna()].merge(
        manifest[["sample_id", "group", "label"]], on="sample_id", how="left", validate="many_to_one")
    table = with_overall_groups(table)
    original_fake = table["score_original"] >= table["threshold"]
    flipped = table["label_flipped"] == 1
    table["n_pred_real"] = ~original_fake
    table["n_pred_fake"] = original_fake
    table["real_to_fake"] = flipped & ~original_fake
    table["fake_to_real"] = flipped & original_fake
    out = table.groupby(CELL + ["threshold_id", "group"], sort=False).agg(
        threshold=("threshold", "first"),
        n=("sample_id", "size"),
        n_pred_real=("n_pred_real", "sum"),
        real_to_fake=("real_to_fake", "sum"),
        n_pred_fake=("n_pred_fake", "sum"),
        fake_to_real=("fake_to_real", "sum"),
    ).reset_index()
    out["flip_rate"] = (out["real_to_fake"] + out["fake_to_real"]) / out["n"]
    # 分母為 0 時留空。
    out["real_to_fake_rate"] = out["real_to_fake"] / out["n_pred_real"].where(out["n_pred_real"] > 0)
    out["fake_to_real_rate"] = out["fake_to_real"] / out["n_pred_fake"].where(out["n_pred_fake"] > 0)
    return out


# ---------------------------------------------------------------- 配對比較

def paired_values(scores: pd.DataFrame, comparisons: list[Comparison],
                  magnitude: bool = False) -> Iterator[tuple[dict, pd.DataFrame]]:
    """逐一產生各比較的逐圖資料：(說明欄位, DataFrame[identity_key, group, a, b])，a 為 first、b 為 second。

    只含兩邊都有分數的圖。magnitude=True 時兩邊都取絕對值。
    """
    valid = scores[scores["score_modified"].notna()]
    cells = {key: part.set_index("sample_id") for key, part in valid.groupby(["model", "perturbation_id"])}
    for model in scores["model"].unique():
        for c in comparisons:
            if (model, c.first) not in cells or (model, c.second) not in cells:
                continue
            first, second = cells[model, c.first], cells[model, c.second]
            ids = first.index.intersection(second.index)
            if ids.empty:
                continue
            pair = (first.loc[ids], second.loc[ids])
            scales = {"probability": [t["delta_score"].to_numpy(float) for t in pair]}
            if model in LOGIT_MODELS:
                scales["logit"] = [logit(t["score_modified"]) - logit(t["score_original"]) for t in pair]
            for scale, (a, b) in scales.items():
                if magnitude:
                    a, b = np.abs(a), np.abs(b)
                info = {"model": model, "comparison": c.name, "contrast": c.contrast, "method": c.method,
                        "strength": c.strength, "scale": scale}
                yield info, pd.DataFrame({"identity_key": pair[0]["identity_key"].to_numpy(),
                                          "group": pair[0]["group"].to_numpy(), "a": a, "b": b}, index=ids)


def paired_stats(scores: pd.DataFrame, comparisons: list[Comparison], n_boot: int = N_BOOTSTRAP,
                 seed: int = SEED, magnitude: bool = False) -> pd.DataFrame:
    """各比較的平均與中位數差、95% CI、正負比例與 Wilcoxon 原始 p 值。

    Wilcoxon 略過差值為 0 的配對，且把每張圖視為獨立（未考慮同一身分的多個版本），只作輔助。
    """
    index, counts = cluster_draws(scores["identity_key"].to_numpy(), n_boot, seed)
    rows = []
    for info, part in paired_values(scores, comparisons, magnitude):
        a, b = part["a"].to_numpy(), part["b"].to_numpy()
        diff = a - b
        means, medians = bootstrap_mean_median(diff, counts[:, part["identity_key"].map(index).to_numpy()])
        row = {**info, "n": len(diff), "n_zero": int((diff == 0).sum()),
               "mean_a": a.mean(), "mean_b": b.mean(), "median_a": np.median(a), "median_b": np.median(b),
               "mean_diff": diff.mean()}
        row["mean_diff_lo"], row["mean_diff_hi"] = interval(means)
        row["median_diff"] = np.median(diff)
        row["median_diff_lo"], row["median_diff_hi"] = interval(medians)
        row["frac_positive"], row["frac_negative"] = (diff > 0).mean(), (diff < 0).mean()
        row["wilcoxon_p"] = float(wilcoxon(diff, method="approx").pvalue) if (diff != 0).any() else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def add_holm(stats: pd.DataFrame) -> pd.DataFrame:
    """Holm 校正：每個「模型 × 尺度」內，遮擋與平滑各為一族。"""
    family = [stats["model"], stats["scale"], stats["method"] == OCCLUDE]
    return stats.assign(wilcoxon_p_holm=stats.groupby(family)["wilcoxon_p"].transform(lambda p: holm(p.to_numpy())))


def group_paired_stats(scores: pd.DataFrame, comparisons: list[Comparison], n_boot: int = N_BOOTSTRAP,
                       seed: int = SEED) -> pd.DataFrame:
    """各來源分組內的配對比較。屬探索性分析，不輸出 p 值。"""
    parts = [paired_stats(part, comparisons, n_boot, seed).assign(group=group)
             for group, part in scores.groupby("group", sort=False)]
    return pd.concat(parts, ignore_index=True).drop(columns="wilcoxon_p")


def group_differences(scores: pd.DataFrame, comparisons: list[Comparison], n_boot: int = N_BOOTSTRAP,
                      seed: int = SEED) -> pd.DataFrame:
    """假圖組與同來源真圖組的配對差值相比：(假組的統計量) − (真組的統計量)。

    兩組有共同身分時（wiki 與 DFF 假圖）一起按身分重抽；沒有時各自獨立重抽。
    """
    keys = {group: part["identity_key"].unique() for group, part in scores.groupby("group")}
    draws = {}
    for real, fake in GROUP_PAIRS:
        if real not in keys or fake not in keys:
            continue
        if np.intersect1d(keys[real], keys[fake]).size:
            shared = cluster_draws(np.concatenate([keys[real], keys[fake]]), n_boot, seed)
            draws[real, fake] = (shared, shared, True)
        else:
            draws[real, fake] = (cluster_draws(keys[real], n_boot, seed),
                                 cluster_draws(keys[fake], n_boot, seed + 1), False)
    rows = []
    for info, part in paired_values(scores, comparisons):
        for (real, fake), (real_draws, fake_draws, by_identity) in draws.items():
            stats = []
            for group, (index, counts) in ((real, real_draws), (fake, fake_draws)):
                sub = part[part["group"] == group]
                if sub.empty:
                    break
                diff = (sub["a"] - sub["b"]).to_numpy()
                boot = bootstrap_mean_median(diff, counts[:, sub["identity_key"].map(index).to_numpy()])
                stats.append((len(diff), diff.mean(), np.median(diff), *boot))
            if len(stats) != 2:
                continue
            (n_r, mean_r, median_r, means_r, medians_r), (n_f, mean_f, median_f, means_f, medians_f) = stats
            row = {**info, "real_group": real, "fake_group": fake, "shared_identities": by_identity,
                   "n_real_group": n_r, "n_fake_group": n_f, "mean_diff_real_group": mean_r,
                   "mean_diff_fake_group": mean_f, "mean_gap": mean_f - mean_r}
            row["mean_gap_lo"], row["mean_gap_hi"] = interval(means_f - means_r)
            row["median_gap"] = median_f - median_r
            row["median_gap_lo"], row["median_gap_hi"] = interval(medians_f - medians_r)
            rows.append(row)
    return pd.DataFrame(rows)


def correct_split_stats(scores: pd.DataFrame, results: pd.DataFrame, comparisons: list[Comparison],
                        n_boot: int = N_BOOTSTRAP, seed: int = SEED,
                        threshold_id: str = "pilot_youden") -> pd.DataFrame:
    """依「原圖是否判對」與實際真假拆成四格，各做一次配對比較。不輸出 p 值。判對與否取決於門檻。"""
    thresholds = results[results["threshold_id"] == threshold_id].drop_duplicates("model").set_index("model")["threshold"]
    correct = (scores["score_original"] >= scores["model"].map(thresholds)) == (scores["label"] == 1)
    parts = []
    for (_, label, ok), sub in scores.groupby([scores["model"], scores["label"], correct], sort=False):
        stats = paired_stats(sub, comparisons, n_boot, seed)
        if not stats.empty:
            parts.append(stats.assign(truth="fake" if label == 1 else "real", correct=bool(ok),
                                      threshold_id=threshold_id).drop(columns="wilcoxon_p"))
    return pd.concat(parts, ignore_index=True)


def frontal_ids(path: Path) -> set[str]:
    """pose_ok_15（偏轉與傾斜都小）的 sample_id。"""
    pose = pd.read_csv(path, usecols=["sample_id", "pose_ok_15"], dtype={"sample_id": str})
    return set(pose.loc[pose["pose_ok_15"] == 1, "sample_id"])


# ---------------------------------------------------------------- 遮擋後還分不分得出真假

def occluded_auc(scores: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> pd.DataFrame:
    """各真假組合遮住部位後的 ROC-AUC，並和同填法的任意隨機位置相比；沒有對照的區域改和原圖相比。"""
    valid = scores[(scores["method"] == OCCLUDE) & scores["score_modified"].notna()]
    cells = {key: part.set_index("sample_id") for key, part in valid.groupby(["model", "perturbation_id"])}
    rows = []
    for real_group, fake_group in GROUP_PAIRS:
        members = scores[scores["group"].isin([real_group, fake_group])]
        if members["group"].nunique() < 2:
            continue
        index, counts = cluster_draws(members["identity_key"].to_numpy(), n_boot, seed)
        for (model, pid), part in cells.items():
            region, kind, method, fill = pid.split("|")
            part = part[part["group"].isin([real_group, fake_group])]
            if kind != "real" or part["group"].nunique() < 2:
                continue
            control = cells.get((model, f"{region}|ctl|{method}|{fill}"))
            if control is not None:
                part = part.loc[part.index.intersection(control.index)]
            reference = part["score_original"] if control is None else control.loc[part.index, "score_modified"]
            is_fake = (part["group"] == fake_group).to_numpy()
            # 第一列權重全為 1，即實際樣本的 AUC；其餘為重抽。
            weights = np.vstack([np.ones(len(part), dtype=np.int32),
                                 counts[:, part["identity_key"].map(index).to_numpy()]])
            occluded = weighted_auc(is_fake, part["score_modified"].to_numpy(), weights)
            compared = weighted_auc(is_fake, reference.to_numpy(), weights)
            diff = occluded - compared
            row = {"model": model, "region": region, "fill": fill, "real_group": real_group, "fake_group": fake_group,
                   "n": len(part), "auc_original": weighted_auc(is_fake, part["score_original"].to_numpy(), weights[:1])[0],
                   "auc_occluded": occluded[0], "reference": "original" if control is None else "ctl",
                   "auc_reference": compared[0], "auc_diff": diff[0]}
            row["auc_diff_lo"], row["auc_diff_hi"] = interval(diff[1:])
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 執行

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def run_info(input_paths: list[Path], manifest_path: Path, pose_path: Path, results: pd.DataFrame) -> dict:
    thresholds = results[["model", "threshold_id", "threshold"]].drop_duplicates()
    saturated = results["model"].isin(LOGIT_MODELS) & (results["score_modified"] >= 1)
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        # 只看程式；結果檔本身是否已提交不影響可重現性。
        "git_dirty": bool(_git("status", "--porcelain", "--", "experiments", "tools")),
        "analyze_sha256": _sha256(Path(__file__)),
        "inputs": [{"path": Path(p).resolve().relative_to(ROOT).as_posix()
                    if Path(p).resolve().is_relative_to(ROOT) else Path(p).name,
                    "sha256": _sha256(Path(p))} for p in input_paths],
        "manifest": manifest_path.name,
        "manifest_sha256": _sha256(manifest_path),
        "pose": pose_path.name,
        "pose_sha256": _sha256(pose_path),
        "n_bootstrap": N_BOOTSTRAP,
        "bootstrap_unit": "identity_key",
        "seed": SEED,
        "n_saturated_logit_scores": len(results[saturated].drop_duplicates(KEY[:3])),
        "thresholds": thresholds.to_dict("records"),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
    }


def build_tables(results: pd.DataFrame, manifest: pd.DataFrame, frontal: set[str]) -> Iterator[tuple[str, pd.DataFrame]]:
    """依序產生 (檔名, 表格)。"""
    scores = score_table(results, manifest)
    comparisons = control_comparisons(scores)
    yield "valid_n", valid_counts(scores)
    yield "delta_stats", delta_stats(scores)
    yield "flip_rates", flip_rates(results, manifest)
    yield "paired_stats", add_holm(paired_stats(scores, comparisons))
    single = [c for c in comparisons if c.strength not in SWEEP_STRENGTHS]
    yield "magnitude_stats", paired_stats(scores, single, magnitude=True).drop(columns="wilcoxon_p")
    yield "fill_differences", paired_stats(scores, fill_comparisons(scores)).drop(columns="wilcoxon_p")
    yield "occluded_auc", occluded_auc(scores)

    # 以下拆解只看灰階遮擋與平滑
    basic = gray_and_smoothing(scores)
    pairs = control_comparisons(basic)
    yield "group_paired_stats", group_paired_stats(basic, pairs)
    yield "group_differences", group_differences(basic, pairs)
    strong = gray_and_smoothing(scores, sweep=False)
    yield "correct_split_stats", correct_split_stats(strong, results, control_comparisons(strong))
    front = basic[basic["sample_id"].isin(frontal)]
    yield "frontal_paired_stats", pd.concat(
        [paired_stats(front, pairs).assign(group="all").drop(columns="wilcoxon_p"), group_paired_stats(front, pairs)],
        ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, nargs="+", default=[DEFAULT_INPUT, STRENGTH_INPUT])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--pose", type=Path, default=DEFAULT_POSE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    results = load_inputs(args.input)
    manifest = load_groups(args.manifest)
    check_results(results, manifest)
    failed = results.loc[results["roi_failed"] == 1, "sample_id"].nunique()
    print(f"檢查通過：{len(results)} 列、{results['sample_id'].nunique()} 張（ROI 失敗 {failed} 張）、"
          f"{results['model'].nunique()} 個模型、{results['perturbation_id'].nunique()} 種擾動", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in build_tables(results, manifest, frontal_ids(args.pose)):
        table.to_csv(args.out / f"{name}.csv", index=False)
        print(f"  {name}.csv：{len(table)} 列", flush=True)
    info = run_info(args.input, args.manifest, args.pose, results)
    (args.out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("輸出：", args.out)


if __name__ == "__main__":
    main()
