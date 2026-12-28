"""遮擋與平滑結果分析（HSIANG）。目前包含讀檔、完整性檢查、有效樣本數、描述統計、配對對照、分組比較、正臉敏感度檢查與判對／判錯拆解。

用法（專案根目錄）：
    python -m experiments.occlusion.analyze

預設讀取兩個結果檔：原本的遮擋與 strong 平滑，以及 light、medium 平滑。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "formal_occlusion_merged" / "perturbations.csv"
STRENGTH_INPUT = ROOT / "results" / "formal_strength_merged" / "perturbations.csv"
DEFAULT_MANIFEST = ROOT / "data" / "test_manifest.csv"
DEFAULT_OUT = ROOT / "docs" / "validation" / "occlusion"
DEFAULT_POSE = ROOT / "docs" / "validation" / "pose" / "pose.csv"
# (真圖組, 假圖組)
GROUP_PAIRS = (("ffhq", "stylegan"), ("wiki", "text2img"), ("wiki", "inpainting"))

KEY = ["sample_id", "model", "perturbation_id", "threshold_id"]
# (source, generator, label) → 分組名稱
GROUPS = {
    ("140k", "", 0): "ffhq",
    ("140k", "stylegan", 1): "stylegan",
    ("dff_wiki", "", 0): "wiki",
    ("dff_text2img", "sd_text2img", 1): "text2img",
    ("dff_inpainting", "sd_inpainting", 1): "inpainting",
}
OCCLUSION_PAIR_REGIONS = ("eyes", "mouth", "cheeks", "forehead", "left_half", "right_half")
SMOOTH_METHODS = ("frequency", "bilateral")
CELL = ["model", "perturbation_id", "region", "method", "strength"]
N_BOOTSTRAP = 2000
SEED = 2026
# CNNDetection 分數大多接近 0，另以 logit 尺度描述；該模型沒有剛好 0 或 1 的分數，不需截斷。
LOGIT_MODELS = ("cnndetection",)


def load_results(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={"sample_id": str, "model": str, "perturbation_id": str, "region": str,
               "method": str, "strength": str, "threshold_id": str, "seed": "Int64"},
    )


def load_inputs(paths: list[Path]) -> pd.DataFrame:
    """串接多個結果檔（原檔不改寫）。列鍵重複或組合不完整由 check_results 擋下。"""
    return pd.concat([load_results(p) for p in paths], ignore_index=True)


def holm_family(strength: str) -> str:
    """light、medium 另成一個比較族，避免改變原有比較的校正後 p 值。"""
    return "strength" if strength in ("light", "medium") else "main"


def load_groups(path: Path) -> pd.DataFrame:
    """回傳 sample_id、label、source、generator、group。出現未知組合時中止。"""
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
    ids = set(manifest["sample_id"])
    if set(results["sample_id"]) != ids:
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
    """每個 (sample, model, perturbation) 一列並併上分組。只供分數統計與計數，不含門檻欄位。"""
    one = results[results["threshold_id"] == results["threshold_id"].iloc[0]]
    one = one.drop(columns=["threshold_id", "threshold", "label_flipped"])
    return one.merge(manifest, on="sample_id", how="left", validate="many_to_one")


def _with_all(table: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([table, table.assign(group="all")], ignore_index=True)


def valid_counts(scores: pd.DataFrame) -> pd.DataFrame:
    """各模型 × 擾動 × 分組的總張數、有效張數與空白原因。"""
    table = _with_all(scores)
    table["valid"] = table["score_modified"].notna()
    table["empty_other"] = ~table["valid"] & (table["roi_failed"] == 0)
    keys = ["model", "perturbation_id", "region", "method", "strength", "group"]
    return table.groupby(keys, sort=False).agg(
        n_total=("sample_id", "size"),
        n_valid=("valid", "sum"),
        n_roi_failed=("roi_failed", "sum"),
        n_empty_other=("empty_other", "sum"),
    ).reset_index()


def comparison_pairs(scores: pd.DataFrame) -> list[tuple[str, str, str, str, str]]:
    """主要配對比較：(名稱, method, strength, 實驗組 ID, 對照組 ID)。依資料中的強度展開。"""
    pairs = []
    strengths = scores[["method", "strength"]].drop_duplicates()
    for method, strength in strengths.itertuples(index=False):
        if method == "occlude":
            for region in OCCLUSION_PAIR_REGIONS:
                pairs.append((region, method, strength,
                              f"{region}|real|{method}|{strength}", f"{region}|ctl|{method}|{strength}"))
        elif method in SMOOTH_METHODS:
            pairs.append(("skin_vs_background", method, strength,
                          f"skin|real|{method}|{strength}", f"background|ctl|{method}|{strength}"))
        else:
            raise ValueError(f"未知的方法 {method!r}")
    return pairs


def paired_counts(scores: pd.DataFrame) -> pd.DataFrame:
    """各配對比較中兩邊的有效張數與兩邊都有分數的張數。"""
    table = _with_all(scores)
    valid = table[table["score_modified"].notna()]
    ids = {key: set(g["sample_id"]) for key, g in valid.groupby(["model", "group", "perturbation_id"])}
    rows = []
    for model in scores["model"].unique():
        for name, method, strength, real, ctl in comparison_pairs(scores):
            for group in table["group"].unique():
                a = ids.get((model, group, real), set())
                b = ids.get((model, group, ctl), set())
                rows.append({"model": model, "comparison": name, "method": method, "strength": strength,
                             "group": group, "n_real": len(a), "n_ctl": len(b), "n_paired": len(a & b)})
    return pd.DataFrame(rows)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if ((p <= 0) | (p >= 1)).any():
        raise ValueError("分數含 0 或 1，logit 需要先決定截斷方式")
    return np.log(p) - np.log1p(-p)


def cluster_draws(keys: np.ndarray, n_boot: int, seed: int) -> tuple[dict, np.ndarray]:
    """以 identity_key 為抽樣單位。回傳 key → 欄號，以及 (n_boot, 身分數) 的抽中次數。"""
    unique = np.unique(keys)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=n_boot)
    return {key: i for i, key in enumerate(unique)}, counts.astype(np.int32)


def bootstrap_mean_median(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """weights 為 (n_boot, n)：每次重抽中各筆資料出現的次數。回傳每次的平均與中位數。

    沒抽到任何有效樣本的重抽（只可能發生在極小的分組）會略過。
    """
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[:, order]
    w = w[w.sum(axis=1) > 0]
    cumulative = w.cumsum(axis=1)
    total = cumulative[:, -1]
    means = (w @ v) / total
    # 展開後第 (total-1)//2 與 total//2 個值的平均，與 np.median 相同。
    low = (cumulative <= ((total - 1) // 2)[:, None]).sum(axis=1)
    high = (cumulative <= (total // 2)[:, None]).sum(axis=1)
    return means, (v[low] + v[high]) / 2


def _interval(draws: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def delta_stats(scores: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> pd.DataFrame:
    """各模型 × 擾動 × 分組的 delta 平均、中位數與 95% percentile bootstrap CI。

    同一分組的所有模型與擾動共用同一批重抽結果。
    """
    table = _with_all(scores)
    rows = []
    for group, members in table.groupby("group", sort=False):
        index, counts = cluster_draws(members["identity_key"].to_numpy(), n_boot, seed)
        for cell, part in members.groupby(CELL, sort=False):
            part = part[part["score_modified"].notna()]
            if part.empty:
                continue
            weights = counts[:, [index[k] for k in part["identity_key"]]]
            measures = {"delta": part["delta_score"].to_numpy(float)}
            if cell[0] in LOGIT_MODELS:
                measures["logit_delta"] = logit(part["score_modified"]) - logit(part["score_original"])
            row = dict(zip(CELL, cell), group=group, n=len(part))
            for name, values in measures.items():
                means, medians = bootstrap_mean_median(values, weights)
                row[f"mean_{name}"] = float(values.mean())
                row[f"mean_{name}_lo"], row[f"mean_{name}_hi"] = _interval(means)
                row[f"median_{name}"] = float(np.median(values))
                row[f"median_{name}_lo"], row[f"median_{name}_hi"] = _interval(medians)
            rows.append(row)
    return pd.DataFrame(rows)


def flip_rates(results: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """翻轉率。real／fake 指模型的判定（score >= threshold 為假），分母是原圖屬於該判定的張數。"""
    table = results[results["score_modified"].notna()].merge(
        manifest[["sample_id", "group"]], on="sample_id", how="left", validate="many_to_one")
    table = _with_all(table)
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


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down 校正後的 p 值，順序與輸入相同。"""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out


def paired_values(scores: pd.DataFrame, magnitude: bool = False):
    """逐一產生各配對比較的逐圖資料：(說明欄位, DataFrame[identity_key, group, a, b])。

    a 為實驗組 delta，b 為對照組 delta，只含兩邊都有分數的圖。magnitude=True 時兩邊都取絕對值。
    """
    valid = scores[scores["score_modified"].notna()]
    cells = {key: part.set_index("sample_id") for key, part in valid.groupby(["model", "perturbation_id"])}
    for model in scores["model"].unique():
        for name, method, strength, real_id, ctl_id in comparison_pairs(scores):
            if (model, real_id) not in cells or (model, ctl_id) not in cells:
                continue
            real, ctl = cells[model, real_id], cells[model, ctl_id]
            ids = real.index.intersection(ctl.index)
            if ids.empty:
                continue
            real, ctl = real.loc[ids], ctl.loc[ids]
            scales = {"probability": (real["delta_score"].to_numpy(float), ctl["delta_score"].to_numpy(float))}
            if model in LOGIT_MODELS:
                scales["logit"] = tuple(logit(t["score_modified"]) - logit(t["score_original"]) for t in (real, ctl))
            for scale, (a, b) in scales.items():
                if magnitude:
                    a, b = np.abs(a), np.abs(b)
                info = {"model": model, "comparison": name, "method": method, "strength": strength, "scale": scale}
                yield info, pd.DataFrame({"identity_key": real["identity_key"].to_numpy(),
                                          "group": real["group"].to_numpy(), "a": a, "b": b}, index=ids)


def paired_stats(scores: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED,
                 group: str = "all", magnitude: bool = False) -> pd.DataFrame:
    """傳入樣本的主要配對比較：diff = 實驗組 delta − 對照組 delta。group 只是輸出的標籤。

    Holm 校正以「模型 × 尺度 × 比較族」為一組（比較族見 holm_family）。Wilcoxon 略過差值為 0 的配對，且把每張圖視為獨立
    （未考慮同一身分的多個版本），故只作輔助；信賴區間以 identity_key 為抽樣單位。
    """
    index, counts = cluster_draws(scores["identity_key"].to_numpy(), n_boot, seed)
    rows = []
    for info, part in paired_values(scores, magnitude):
        a, b = part["a"].to_numpy(), part["b"].to_numpy()
        diff = a - b
        means, medians = bootstrap_mean_median(diff, counts[:, [index[k] for k in part["identity_key"]]])
        test = wilcoxon(diff, method="approx") if (diff != 0).any() else None
        row = {k: info[k] for k in ("model", "comparison", "method", "strength")}
        row |= {"group": group, "scale": info["scale"], "n": len(diff), "n_zero": int((diff == 0).sum()),
               "mean_real": a.mean(), "mean_ctl": b.mean(),
               "median_real": np.median(a), "median_ctl": np.median(b), "mean_diff": diff.mean()}
        row["mean_diff_lo"], row["mean_diff_hi"] = _interval(means)
        row["median_diff"] = np.median(diff)
        row["median_diff_lo"], row["median_diff_hi"] = _interval(medians)
        row["frac_positive"] = (diff > 0).mean()
        row["frac_negative"] = (diff < 0).mean()
        row["wilcoxon_p"] = 1.0 if test is None else float(test.pvalue)
        row["holm_family"] = holm_family(info["strength"])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["wilcoxon_p_holm"] = out.groupby(["model", "scale", "holm_family"])["wilcoxon_p"].transform(lambda p: holm(p.to_numpy()))
    return out


def group_paired_stats(scores: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> pd.DataFrame:
    """各分組內的配對比較。屬探索性分析，不輸出 p 值。"""
    parts = [paired_stats(scores[scores["group"] == group], n_boot, seed, group)
             for group in scores["group"].unique()]
    return pd.concat(parts, ignore_index=True).drop(columns=["wilcoxon_p", "wilcoxon_p_holm"])


def group_differences(scores: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> pd.DataFrame:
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
    for info, part in paired_values(scores):
        for (real, fake), (real_draws, fake_draws, by_identity) in draws.items():
            stats = []
            for group, (index, counts) in ((real, real_draws), (fake, fake_draws)):
                sub = part[part["group"] == group]
                if sub.empty:
                    break
                diff = (sub["a"] - sub["b"]).to_numpy()
                boot = bootstrap_mean_median(diff, counts[:, [index[k] for k in sub["identity_key"]]])
                stats.append((len(diff), diff.mean(), np.median(diff), *boot))
            if len(stats) != 2:
                continue
            (n_r, mean_r, median_r, means_r, medians_r), (n_f, mean_f, median_f, means_f, medians_f) = stats
            row = {**info, "real_group": real, "fake_group": fake, "shared_identities": by_identity,
                   "n_real_group": n_r, "n_fake_group": n_f, "mean_diff_real_group": mean_r,
                   "mean_diff_fake_group": mean_f, "mean_gap": mean_f - mean_r}
            row["mean_gap_lo"], row["mean_gap_hi"] = _interval(means_f - means_r)
            row["median_gap"] = median_f - median_r
            row["median_gap_lo"], row["median_gap_hi"] = _interval(medians_f - medians_r)
            rows.append(row)
    return pd.DataFrame(rows)


def correct_split_stats(scores: pd.DataFrame, results: pd.DataFrame, n_boot: int = N_BOOTSTRAP,
                        seed: int = SEED, threshold_id: str = "pilot_youden") -> pd.DataFrame:
    """依「原圖是否判對」與實際真假拆成四格，各做一次配對比較。不輸出 p 值。

    只含原本的設定（遮擋與 strong 平滑）。判對與否取決於門檻。
    """
    thresholds = results[results["threshold_id"] == threshold_id].drop_duplicates("model")
    thresholds = thresholds.set_index("model")["threshold"]
    main = scores[~scores["strength"].isin(["light", "medium"])]
    correct = (main["score_original"] >= main["model"].map(thresholds)) == (main["label"] == 1)
    parts = []
    for (model, label, ok), sub in main.groupby([main["model"], main["label"], correct], sort=False):
        if next(paired_values(sub), None) is None:
            continue
        stats = paired_stats(sub, n_boot, seed).drop(columns=["wilcoxon_p", "wilcoxon_p_holm", "holm_family", "group"])
        stats.insert(4, "truth", "fake" if label == 1 else "real")
        stats.insert(5, "correct", bool(ok))
        stats.insert(6, "threshold_id", threshold_id)
        parts.append(stats)
    return pd.concat(parts, ignore_index=True)


def magnitude_stats(scores: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> pd.DataFrame:
    """同 paired_stats，但比較分數變動幅度 |delta|（不分升降）。只含遮擋與 strong 平滑，不輸出 p 值。"""
    main = scores[~scores["strength"].isin(["light", "medium"])]
    stats = paired_stats(main, n_boot, seed, magnitude=True)
    return stats.drop(columns=["wilcoxon_p", "wilcoxon_p_holm", "holm_family"])


def frontal_ids(path: Path) -> set[str]:
    """pose_ok_15（偏轉與傾斜都小）的 sample_id。"""
    pose = pd.read_csv(path, usecols=["sample_id", "pose_ok_15"], dtype={"sample_id": str})
    return set(pose.loc[pose["pose_ok_15"] == 1, "sample_id"])


def frontal_paired_stats(scores: pd.DataFrame, ids: set[str], n_boot: int = N_BOOTSTRAP,
                         seed: int = SEED) -> pd.DataFrame:
    """只用正臉的配對比較（全部與各分組），不輸出 p 值。"""
    frontal = scores[scores["sample_id"].isin(ids)]
    parts = [paired_stats(frontal, n_boot, seed), group_paired_stats(frontal, n_boot, seed)]
    return pd.concat(parts, ignore_index=True).drop(columns=["wilcoxon_p", "wilcoxon_p_holm"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def run_info(input_paths: list[Path], manifest_path: Path, results: pd.DataFrame) -> dict:
    thresholds = results[["model", "threshold_id", "threshold"]].drop_duplicates()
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
        "n_bootstrap": N_BOOTSTRAP,
        "bootstrap_unit": "identity_key",
        "seed": SEED,
        "thresholds": thresholds.to_dict("records"),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
    }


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
    scores = score_table(results, manifest)

    args.out.mkdir(parents=True, exist_ok=True)
    valid_counts(scores).to_csv(args.out / "valid_n.csv", index=False)
    paired_counts(scores).to_csv(args.out / "paired_n.csv", index=False)
    delta_stats(scores).to_csv(args.out / "delta_stats.csv", index=False)
    flip_rates(results, manifest).to_csv(args.out / "flip_rates.csv", index=False)
    paired_stats(scores).to_csv(args.out / "paired_stats.csv", index=False)
    group_paired_stats(scores).to_csv(args.out / "group_paired_stats.csv", index=False)
    group_differences(scores).to_csv(args.out / "group_differences.csv", index=False)
    correct_split_stats(scores, results).to_csv(args.out / "correct_split_stats.csv", index=False)
    magnitude_stats(scores).to_csv(args.out / "magnitude_stats.csv", index=False)
    frontal_paired_stats(scores, frontal_ids(args.pose)).to_csv(args.out / "frontal_paired_stats.csv", index=False)
    info = run_info(args.input, args.manifest, results)
    info["pose"], info["pose_sha256"] = args.pose.name, _sha256(args.pose)
    (args.out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")

    failed = scores.loc[scores["roi_failed"] == 1, ["sample_id", "group"]].drop_duplicates()
    print(f"檢查通過：{len(results)} 列、{scores['sample_id'].nunique()} 張、"
          f"{scores['model'].nunique()} 個模型、{scores['perturbation_id'].nunique()} 種擾動、"
          f"{results['threshold_id'].nunique()} 個門檻")
    print("各組張數：", manifest["group"].value_counts().to_dict())
    print(f"ROI 失敗 {len(failed)} 張：", failed["group"].value_counts().to_dict())
    print("輸出：", args.out)


if __name__ == "__main__":
    main()
