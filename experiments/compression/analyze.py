"""壓縮強度測試的統計分析。

讀取 results/compression/<model>/<level>.csv，對每個模型、壓縮等級、比較組計算：
  - ROC-AUC 與 95% 信賴區間（沿用 performance/metrics.py 的 identity 叢集 bootstrap）
  - 與 PNG 對照組的配對差 ΔAUC（同一批圖、同一組 bootstrap 樣本），雙尾 bootstrap p，Holm 校正
  - 固定 pilot Youden 門檻下的召回率（假圖抓到的比例）與特異度（真圖判對的比例）

輸出到 --out：compression_long.csv、compression_delta.csv、compression_summary.md、compression_auc.png

範例：
    python -m experiments.compression.analyze
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.performance.metrics import bootstrap_indices, ci, holm

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["cnndetection", "syntheticsight", "univfd"]
LEVELS = ["png", "q95", "q90", "q90_444", "q75", "q50", "q30", "half75"]
LEVEL_LABEL = {"png": "PNG", "q95": "Q95", "q90": "Q90", "q90_444": "Q90 4:4:4", "q75": "Q75",
               "q50": "Q50", "q30": "Q30", "half75": "½ size + Q75"}
GROUPS = {"GAN": ["ffhq", "stylegan"], "DFF_text2img": ["wiki", "text2img"],
          "DFF_inpainting": ["wiki", "inpainting"]}
GROUP_LABEL = {"GAN": "StyleGAN vs FFHQ", "DFF_text2img": "text2img vs wiki",
               "DFF_inpainting": "inpainting vs wiki"}
MODEL_LABEL = {"cnndetection": "CNNDetection", "syntheticsight": "SyntheticSight", "univfd": "UnivFD"}


def load_scores(results: Path, man: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    scores = {}
    for m in MODELS:
        for lv in LEVELS:
            t = pd.read_csv(results / m / f"{lv}.csv").set_index("sample_id")
            if set(t.index) != set(man.sample_id) or t.score_fake.isna().any():
                raise ValueError(f"{m}/{lv}.csv 的樣本和清單不一致")
            scores[(m, lv)] = t.loc[man.sample_id, "score_fake"].to_numpy()
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/test_manifest.csv")
    ap.add_argument("--results", default="results/compression")
    ap.add_argument("--thresholds", default="docs/validation/formal_results/pilot_thresholds_youden.json")
    ap.add_argument("--out", default="docs/validation/compression")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    man = pd.read_csv(ROOT / args.manifest)
    y_all = man.label.to_numpy()
    scores = load_scores(ROOT / args.results, man)
    thr = {k: v["candidate_threshold"] for k, v in
           json.loads((ROOT / args.thresholds).read_text(encoding="utf-8"))["models"].items()}
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows, deltas = [], []
    for g, subsets in GROUPS.items():
        idx = np.flatnonzero(man.subset.isin(subsets).to_numpy())
        y = y_all[idx]
        boots = bootstrap_indices(man, idx, args.bootstrap, rng)  # 同一組樣本給所有模型與等級 → 配對
        for m in MODELS:
            auc_b = {}
            for lv in LEVELS:
                s = scores[(m, lv)]
                est = roc_auc_score(y, s[idx])
                auc_b[lv] = np.array([roc_auc_score(y_all[b], s[b]) for b in boots])
                lo, hi = ci(auc_b[lv])
                pred = s[idx] >= thr[m]
                rows.append(dict(model=m, level=lv, group=g, auc=est, ci_low=lo, ci_high=hi,
                                 recall_youden=pred[y == 1].mean(), specificity_youden=(~pred[y == 0]).mean(),
                                 median_score_real=np.median(s[idx][y == 0]),
                                 median_score_fake=np.median(s[idx][y == 1])))
            base = rows[-len(LEVELS)]["auc"]
            for lv in LEVELS[1:]:
                d = auc_b[lv] - auc_b["png"]
                lo, hi = ci(d)
                est = next(r["auc"] for r in rows if r["model"] == m and r["group"] == g and r["level"] == lv)
                deltas.append(dict(model=m, group=g, level=lv, auc_png=base, auc_level=est,
                                   delta_auc=est - base, ci_low=lo, ci_high=hi,
                                   bootstrap_p=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))

    long = pd.DataFrame(rows)
    delta = pd.DataFrame(deltas)
    delta["p_holm"] = holm(delta.bootstrap_p.to_numpy())
    delta["p_resolution"] = 1 / args.bootstrap
    long.to_csv(out / "compression_long.csv", index=False)
    delta.to_csv(out / "compression_delta.csv", index=False)

    # ---------- summary.md
    lines = ["# 壓縮強度測試結果", "",
             f"正式測試清單 2,302 張，真圖與假圖做相同處理。Bootstrap {args.bootstrap} 次（seed {args.seed}），"
             "以 identity 叢集抽樣；ΔAUC 為同一批 bootstrap 樣本的配對差，對全部 "
             f"{len(delta)} 個比較做 Holm 校正。召回率與特異度使用固定的 pilot Youden 門檻。", ""]
    for g in GROUPS:
        lines += [f"## {GROUP_LABEL[g]}", "", "| 壓縮 | " + " | ".join(MODEL_LABEL[m] for m in MODELS) + " |",
                  "| --- |" + " ---: |" * len(MODELS)]
        for lv in LEVELS:
            cells = []
            for m in MODELS:
                r = long[(long.model == m) & (long.group == g) & (long.level == lv)].iloc[0]
                cell = f"{r.auc:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"
                if lv != "png":
                    d = delta[(delta.model == m) & (delta.group == g) & (delta.level == lv)].iloc[0]
                    mark = "**" if d.p_holm < 0.05 else ""
                    cell += f" {mark}Δ{d.delta_auc:+.3f}{mark}"
                cells.append(cell)
            lines.append(f"| {LEVEL_LABEL[lv]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["粗體 Δ = 與 PNG 相比 Holm p < 0.05。", "",
              "## 固定門檻下的召回率／特異度（pilot Youden）", "",
              "| 模型 | 比較組 | " + " | ".join(LEVEL_LABEL[lv] for lv in LEVELS) + " |",
              "| --- | --- |" + " ---: |" * len(LEVELS)]
    for m in MODELS:
        for g in GROUPS:
            sub = long[(long.model == m) & (long.group == g)].set_index("level")
            lines.append(f"| {MODEL_LABEL[m]} | {GROUP_LABEL[g]} | " + " | ".join(
                f"{sub.loc[lv, 'recall_youden']:.0%} / {sub.loc[lv, 'specificity_youden']:.0%}" for lv in LEVELS) + " |")
    lines += ["", "格式：召回率（假圖抓到）／ 特異度（真圖判對）。"]
    (out / "compression_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"cnndetection": "#8c5e44", "syntheticsight": "#c19378", "univfd": "#2e3f47"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    x = np.arange(len(LEVELS))
    for ax, g in zip(axes, GROUPS):
        for m in MODELS:
            sub = long[(long.model == m) & (long.group == g)].set_index("level").loc[LEVELS]
            ax.plot(x, sub.auc, marker="o", color=colors[m], label=MODEL_LABEL[m], lw=2)
            ax.fill_between(x, sub.ci_low, sub.ci_high, color=colors[m], alpha=0.15, lw=0)
        ax.axhline(0.5, color="#999", ls="--", lw=1)
        ax.set_xticks(x, [LEVEL_LABEL[lv] for lv in LEVELS], rotation=40, ha="right", fontsize=9)
        ax.set_title(GROUP_LABEL[g], fontsize=11)
        ax.set_ylim(0.3, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "compression_auc.png", dpi=200)
    print(f"完成：{out}")


if __name__ == "__main__":
    main()
