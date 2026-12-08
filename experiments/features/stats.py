"""YUZI 第二階段：臉部特徵的組間統計，以及特徵與三模型分數的相關。

從專案根目錄執行（features.csv 由 DA 的 experiments.features.run 產生）：

    python -m experiments.features.stats --features results/features_test_v1/features.csv

輸入
    data/test_manifest.csv                                   分組、配對、upscale、JPEG 資訊
    <features.csv>                                           每張圖一列，含 roi_failed
    docs/validation/formal_results/<model>/predictions.csv   三模型 score_fake

輸出（results/features_stats/）
    missingness.csv         roi_failed 與各特徵缺值率（按 subset），同來源 real vs fake 的 Fisher 檢定
    kruskal.csv             Kruskal-Wallis：真人／GAN／Diffusion 三組，以及五個 subset
    dunn.csv                Dunn 事後比較（Holm 校正）＋ Cliff's delta
    within_source.csv       同來源比較（FFHQ vs StyleGAN、wiki vs text2img、wiki vs inpainting）：
                            Mann-Whitney U、Cliff's delta [95% CI]；wiki vs inpainting 另做配對 Wilcoxon
    confounds.csv           特徵與 upscale（DFF 放大倍率）、原圖 JPEG 品質的 Spearman
    score_correlation.csv   三模型 score_fake 與特徵的 Spearman（在每個 subset 內，Holm 校正）
    within_source_frontal.csv   （有 --pose 時）只看正臉的同來源比較
    violin_<feature>.png    五個 subset 的 violin plot
    summary.md              報告用的主要表格
    run_info.json           輸入檔 SHA-256 與設定

方法要點
    * roi_failed = 1 的樣本不參與該特徵的檢定，但在 missingness.csv 記錄比例；
      若某組失敗率明顯較高（例如 inpainting），結論要註明可能的選擇偏誤。
    * 「真人 vs 生成」的主要結論看同來源比較（within_source），因為兩個真人來源
      （FFHQ、wiki）本身差異很大；三組 Kruskal-Wallis 依原計畫保留作總覽。
    * 分數相關在每個 subset 內計算（標籤固定），避免把「真假差異」誤當成「特徵與分數相關」。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("cnndetection", "syntheticsight", "univfd")
SUBSETS = ("ffhq", "stylegan", "wiki", "text2img", "inpainting")
FAMILY = {"ffhq": "real", "wiki": "real", "stylegan": "GAN", "text2img": "diffusion", "inpainting": "diffusion"}
WITHIN = (("GAN", "ffhq", "stylegan"), ("DFF", "wiki", "text2img"), ("DFF", "wiki", "inpainting"))
# DA face_features_v1 (docs/ROI_PHASE2.md §7): name -> direction note
FEATURES = {
    "shape_symmetry": "越低越對稱",
    "image_symmetry": "越高越對稱",
    "proportion_typicality": "越低越接近參考比例",
    "skin_smoothness": "越低越平滑",
    "cheek_laplacian_variance": "越低越平滑",
    "forehead_laplacian_variance": "越低越平滑",
    "skin_tone_uniformity": "越低越均勻",
    "cheek_lab_std": "越低越均勻",
    "forehead_lab_std": "越低越均勻",
}
COLORS = {"ffhq": "#257de0", "stylegan": "#f47230", "wiki": "#00b894",
          "text2img": "#f2a600", "inpainting": "#ee7fac"}   # validated categorical order (dataviz)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def holm(p: pd.Series) -> pd.Series:
    p = p.astype(float)
    ok = p.notna()
    vals = p[ok].to_numpy()
    order = np.argsort(vals)
    m = len(vals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * vals[i])
        adj[i] = min(1.0, running)
    out = pd.Series(np.nan, index=p.index)
    out[ok] = adj
    return out


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(x > y) - P(x < y); x = second group (e.g. fake), y = reference (e.g. real)."""
    if len(x) == 0 or len(y) == 0:
        return np.nan
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def dunn(values: list[np.ndarray], names: list[str]) -> list[dict]:
    allv = np.concatenate(values)
    ranks = stats.rankdata(allv)
    n_total = len(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12 * (n_total - 1))
    mean_r, start = [], 0
    for v in values:
        mean_r.append(ranks[start:start + len(v)].mean())
        start += len(v)
    out = []
    for i, j in combinations(range(len(values)), 2):
        se = np.sqrt((n_total * (n_total + 1) / 12 - tie) * (1 / len(values[i]) + 1 / len(values[j])))
        z = (mean_r[j] - mean_r[i]) / se
        out.append(dict(group_a=names[i], group_b=names[j], z=z, p=2 * stats.norm.sf(abs(z)),
                        cliffs_delta_b_vs_a=cliffs_delta(values[j], values[i])))
    return out


def boot_delta(x, y, B, rng):
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan
    d = [cliffs_delta(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(B)]
    return tuple(np.percentile(d, [2.5, 97.5]))


def load(args):
    man = pd.read_csv(ROOT / args.manifest, dtype={"pair_id": str}, keep_default_na=False)
    man["label"] = man.label.astype(int)
    for c in ("upscale", "jpeg_q_est"):
        man[c] = pd.to_numeric(man[c], errors="coerce")
    feat_path = Path(args.features)
    feat_path = feat_path if feat_path.is_absolute() else ROOT / feat_path
    feat = pd.read_csv(feat_path)
    if not feat.sample_id.is_unique:
        raise ValueError("features.csv 的 sample_id 重複")
    missing = set(man.sample_id) - set(feat.sample_id)
    if missing:
        raise ValueError(f"features.csv 少了 {len(missing)} 個清單中的 sample_id")
    features = [f for f in FEATURES if f in feat.columns]
    if not features:
        raise ValueError(f"features.csv 沒有任何預期的特徵欄位：{list(FEATURES)}")
    df = man.merge(feat[["sample_id", "roi_failed", *features]], on="sample_id", how="left")
    df["roi_failed"] = df.roi_failed.fillna(1).astype(int)
    for f in features:
        df.loc[df.roi_failed == 1, f] = np.nan
    files = {"features": {"path": str(args.features), "sha256": sha256(feat_path)},
             "manifest": {"path": args.manifest, "sha256": sha256(ROOT / args.manifest)}}
    for m in MODELS:
        p = ROOT / args.results_dir / m / "predictions.csv"
        pr = pd.read_csv(p, usecols=["sample_id", "score_fake"])
        df = df.merge(pr.rename(columns={"score_fake": f"score_{m}"}), on="sample_id", how="left")
        files[m] = {"path": p.relative_to(ROOT).as_posix(), "sha256": sha256(p)}
    return df, features, files


def violin(df, feature, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC",
                                       "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    data = [df.loc[df.subset == s, feature].dropna().to_numpy() for s in SUBSETS]
    allv = np.concatenate(data)
    # 全為正值且「範圍很寬」或「長尾很長」時改用 log10，避免少數極端值把小提琴壓扁
    use_log = all(len(d) and (d > 0).all() for d in data) and (
        np.nanpercentile(allv, 99) / max(np.nanpercentile(allv, 1), 1e-12) > 100
        or np.nanmax(allv) / max(np.nanmedian(allv), 1e-12) > 20)
    plot = [np.log10(d) if use_log else d for d in data]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    parts = ax.violinplot([p if len(p) else [np.nan] for p in plot], showextrema=False, widths=0.8)
    for body, s in zip(parts["bodies"], SUBSETS):
        body.set_facecolor(COLORS[s]); body.set_edgecolor("white"); body.set_linewidth(2); body.set_alpha(0.85)
    for i, p in enumerate(plot, start=1):
        if len(p):
            q1, med, q3 = np.percentile(p, [25, 50, 75])
            ax.vlines(i, q1, q3, color="#191919", linewidth=2)
            ax.scatter([i], [med], s=24, color="white", edgecolor="#191919", zorder=3)
    ax.set_xticks(range(1, 6), [f"{s}\n(n={len(d)})" for s, d in zip(SUBSETS, data)], color="#191919")
    ax.set_ylabel(f"log10({feature})" if use_log else feature, color="#191919")
    ax.set_title(f"{feature}（{FEATURES[feature]}）", color="#191919", loc="left", fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc"); ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666"); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / f"violin_{feature}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="DA 的 features.csv")
    ap.add_argument("--manifest", default="data/test_manifest.csv")
    ap.add_argument("--results-dir", default="docs/validation/formal_results")
    ap.add_argument("--out", default="results/features_stats")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--pose", default=None,
                    help="experiments.features.pose 的 pose.csv；提供時加做姿勢干擾檢查與只看正臉的同來源比較")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    df, features, files = load(args)
    df["family"] = df.subset.map(FAMILY)
    if args.pose:
        pp = Path(args.pose)
        pp = pp if pp.is_absolute() else ROOT / pp
        pose = pd.read_csv(pp)[["sample_id", "yaw_dev", "roll_deg", "pose_ok_15"]]
        df = df.merge(pose, on="sample_id", how="left")
        df["abs_roll"] = df.roll_deg.abs()
        files["pose"] = {"path": str(args.pose), "sha256": sha256(pp)}

    # ---- missingness
    miss = []
    for s in SUBSETS:
        g = df[df.subset == s]
        row = dict(subset=s, n=len(g), roi_failed=int(g.roi_failed.sum()), roi_failed_rate=g.roi_failed.mean())
        row.update({f"missing_{f}": g[f].isna().mean() for f in features})
        miss.append(row)
    miss = pd.DataFrame(miss)
    fisher = []
    for comp, a, b in WITHIN:
        ga, gb = df[df.subset == a], df[df.subset == b]
        table = [[int(ga.roi_failed.sum()), int((1 - ga.roi_failed).sum())],
                 [int(gb.roi_failed.sum()), int((1 - gb.roi_failed).sum())]]
        fisher.append(dict(comparison=f"{a} vs {b}", failed_a=table[0][0], failed_b=table[1][0],
                           fisher_p=stats.fisher_exact(table)[1]))
    miss.to_csv(out / "missingness.csv", index=False)
    pd.DataFrame(fisher).to_csv(out / "missingness_tests.csv", index=False)

    # ---- Kruskal-Wallis + Dunn (family level as planned, and subset level)
    kw, dn = [], []
    for level, col, groups in (("family", "family", ["real", "GAN", "diffusion"]), ("subset", "subset", list(SUBSETS))):
        for f in features:
            vals = [df.loc[df[col] == g, f].dropna().to_numpy() for g in groups]
            if min(len(v) for v in vals) < 2:
                continue
            h, p = stats.kruskal(*vals)
            n = sum(len(v) for v in vals)
            kw.append(dict(level=level, feature=f, H=h, p=p, epsilon_sq=(h - len(vals) + 1) / (n - len(vals)), n=n,
                           **{f"median_{g}": np.median(v) for g, v in zip(groups, vals)}))
            for r in dunn(vals, groups):
                dn.append(dict(level=level, feature=f, **r))
    kw, dn = pd.DataFrame(kw), pd.DataFrame(dn)
    kw["p_holm"] = kw.groupby("level", group_keys=False).p.apply(holm)
    dn["p_holm"] = dn.groupby(["level", "feature"], group_keys=False).p.apply(holm)
    kw.to_csv(out / "kruskal.csv", index=False)
    dn.to_csv(out / "dunn.csv", index=False)

    # ---- within-source comparisons (primary)
    ws = []
    for comp, a, b in WITHIN:
        for f in features:
            x = df.loc[df.subset == b, f].dropna().to_numpy()   # fake
            y = df.loc[df.subset == a, f].dropna().to_numpy()   # real
            if len(x) < 2 or len(y) < 2:
                continue
            lo, hi = boot_delta(x, y, args.bootstrap, rng)
            row = dict(comparison=f"{a} vs {b}", feature=f, direction=FEATURES[f], n_real=len(y), n_fake=len(x),
                       median_real=np.median(y), median_fake=np.median(x),
                       mwu_p=stats.mannwhitneyu(x, y, alternative="two-sided").pvalue,
                       cliffs_delta_fake_vs_real=cliffs_delta(x, y), delta_ci_low=lo, delta_ci_high=hi)
            if b == "inpainting":   # same photo: paired test on pair_id
                pr = df[df.subset.isin([a, b])].pivot_table(index="pair_id", columns="subset", values=f).dropna()
                if len(pr) >= 10:
                    row.update(paired_n=len(pr), paired_wilcoxon_p=stats.wilcoxon(pr[b], pr[a]).pvalue,
                               paired_median_diff=float((pr[b] - pr[a]).median()))
            ws.append(row)
    ws = pd.DataFrame(ws)
    ws["mwu_p_holm"] = holm(ws.mwu_p)
    if "paired_wilcoxon_p" in ws:
        ws["paired_p_holm"] = holm(ws.paired_wilcoxon_p)
    ws.to_csv(out / "within_source.csv", index=False)

    # ---- same comparison on frontal faces only (pose_ok_15 == 1)
    ws_pose = pd.DataFrame()
    if args.pose:
        rows_p = []
        fr = df[df.pose_ok_15 == 1]
        for comp, a, b in WITHIN:
            for f in features:
                x = fr.loc[fr.subset == b, f].dropna().to_numpy()
                y = fr.loc[fr.subset == a, f].dropna().to_numpy()
                if len(x) < 2 or len(y) < 2:
                    continue
                lo, hi = boot_delta(x, y, args.bootstrap, rng)
                rows_p.append(dict(comparison=f"{a} vs {b}", feature=f, n_real=len(y), n_fake=len(x),
                                   mwu_p=stats.mannwhitneyu(x, y, alternative="two-sided").pvalue,
                                   cliffs_delta_fake_vs_real=cliffs_delta(x, y), delta_ci_low=lo, delta_ci_high=hi))
        ws_pose = pd.DataFrame(rows_p)
        ws_pose["mwu_p_holm"] = holm(ws_pose.mwu_p)
        ws_pose.to_csv(out / "within_source_frontal.csv", index=False)

    # ---- confounds: upscaling (DFF crops) and original JPEG quality (wiki)
    cf = []
    for f in features:
        for s in ("wiki", "text2img", "inpainting"):
            g = df[(df.subset == s)][[f, "upscale"]].dropna()
            if len(g) > 10:
                r = stats.spearmanr(g[f], g.upscale)
                cf.append(dict(feature=f, subset=s, covariate="upscale", rho=r.statistic, p=r.pvalue, n=len(g)))
        for cov in (("yaw_dev", "abs_roll") if args.pose else ()):
            for s_ in SUBSETS:
                g = df[df.subset == s_][[f, cov]].dropna()
                if len(g) > 10:
                    r = stats.spearmanr(g[f], g[cov])
                    cf.append(dict(feature=f, subset=s_, covariate=cov, rho=r.statistic, p=r.pvalue, n=len(g)))
        g = df[df.subset == "wiki"][[f, "jpeg_q_est"]].dropna()
        if len(g) > 10:
            r = stats.spearmanr(g[f], g.jpeg_q_est)
            cf.append(dict(feature=f, subset="wiki", covariate="jpeg_q_est", rho=r.statistic, p=r.pvalue, n=len(g)))
    cf = pd.DataFrame(cf)
    if len(cf):
        cf["p_holm"] = holm(cf.p)
    cf.to_csv(out / "confounds.csv", index=False)

    # ---- score vs feature (within subset: label is fixed)
    sc = []
    for m in MODELS:
        for s in SUBSETS:
            for f in features:
                g = df[df.subset == s][[f, f"score_{m}"]].dropna()
                if len(g) > 10 and g[f"score_{m}"].nunique() > 1:
                    r = stats.spearmanr(g[f], g[f"score_{m}"])
                    sc.append(dict(model=m, subset=s, label=int(s in ("stylegan", "text2img", "inpainting")),
                                   feature=f, rho=r.statistic, p=r.pvalue, n=len(g)))
    sc = pd.DataFrame(sc)
    sc["p_holm"] = sc.groupby(["model", "subset"], group_keys=False).p.apply(holm)
    sc.to_csv(out / "score_correlation.csv", index=False)

    if not args.no_plots:
        for f in features:
            violin(df, f, out)

    write_summary(miss, fisher, kw, ws, cf, sc, features, out, ws_pose)
    (out / "run_info.json").write_text(json.dumps(dict(
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"), inputs=files,
        features=features, bootstrap=args.bootstrap, seed=args.seed,
        notes=["roi_failed rows excluded per feature; see missingness.csv",
               "Cliff's delta = P(fake > real) - P(fake < real)",
               "Holm: kruskal within level; dunn within level x feature; within_source across all rows; "
               "score_correlation within model x subset"]), indent=2, ensure_ascii=False))
    print(f"輸出：{out.relative_to(ROOT).as_posix()}/")


def write_summary(miss, fisher, kw, ws, cf, sc, features, out, ws_pose=None):
    L = ["# 臉部特徵統計（正式 test）", "", "## ROI 定位失敗", "",
         miss[["subset", "n", "roi_failed", "roi_failed_rate"]].round(3).to_markdown(index=False), "",
         pd.DataFrame(fisher).round(4).to_markdown(index=False), "",
         "## 同來源比較（主要結論）", "",
         "Cliff's delta > 0 代表假圖的數值較高；方向的意義見「方向」欄。", "",
         "| 比較 | 特徵 | 方向 | 中位數 real → fake | Cliff's δ [95% CI] | MWU p (Holm) |",
         "|---|---|---|---|---|---|"]
    for _, r in ws.iterrows():
        L.append(f"| {r.comparison} | {r.feature} | {r.direction} | {r.median_real:.4g} → {r.median_fake:.4g} | "
                 f"{r.cliffs_delta_fake_vs_real:+.3f} [{r.delta_ci_low:+.3f}, {r.delta_ci_high:+.3f}] | {r.mwu_p_holm:.3g} |")
    if ws_pose is not None and len(ws_pose):
        L += ["", "## 同來源比較：只看正臉（pose_ok_15）", "",
              "若這裡的效果量明顯小於上表，代表上表的差異有一部分來自頭部姿勢。", "",
              "| 比較 | 特徵 | n real / fake | Cliff's δ [95% CI] | MWU p (Holm) |", "|---|---|---|---|---|"]
        for _, r in ws_pose.iterrows():
            L.append(f"| {r.comparison} | {r.feature} | {r.n_real} / {r.n_fake} | {r.cliffs_delta_fake_vs_real:+.3f} "
                     f"[{r.delta_ci_low:+.3f}, {r.delta_ci_high:+.3f}] | {r.mwu_p_holm:.3g} |")
    fam = kw[kw.level == "family"]
    L += ["", "## Kruskal-Wallis（真人／GAN／Diffusion）", "",
          fam[["feature", "H", "p_holm", "epsilon_sq", "median_real", "median_GAN", "median_diffusion"]]
          .round(4).to_markdown(index=False), "", "## 與模型分數的 Spearman 相關（|ρ| ≥ 0.2 或 Holm p < 0.05）", ""]
    top = sc[(sc.rho.abs() >= 0.2) | (sc.p_holm < 0.05)].sort_values(["model", "subset", "p_holm"])
    L.append(top[["model", "subset", "feature", "rho", "p_holm", "n"]].round(4).to_markdown(index=False)
             if len(top) else "沒有符合條件的相關。")
    if len(cf):
        L += ["", "## 干擾因素（|ρ| ≥ 0.2）", ""]
        t = cf[cf.rho.abs() >= 0.2]
        L.append(t.round(4).to_markdown(index=False) if len(t) else "沒有 |ρ| ≥ 0.2 的干擾相關。")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
