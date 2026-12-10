"""由分析結果表畫圖，不重新計算。

用法（專案根目錄，需先跑 analyze）：
    python -m experiments.occlusion.plots
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from experiments.occlusion import analyze

OUT = analyze.ROOT / "docs" / "figures"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TOWARD_REAL, TOWARD_FAKE, REGION, CONTROL = "#257de0", "#ec4647", "#f47230", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("real_fake", [TOWARD_REAL, "#efefef", TOWARD_FAKE])

MODELS = ("cnndetection", "syntheticsight", "univfd")
MODEL_NAMES = {"cnndetection": "CNNDetection", "syntheticsight": "SyntheticSight", "univfd": "UnivFD"}
REGIONS = ("eyes", "mouth", "cheeks", "forehead", "left_half", "right_half")
REGION_NAMES = {"eyes": "Eyes", "mouth": "Mouth", "cheeks": "Cheeks", "forehead": "Forehead",
                "skin": "Skin", "background": "Background", "left_half": "Left half", "right_half": "Right half"}
METHOD_NAMES = {"frequency": "frequency", "bilateral": "bilateral"}
GROUPS = ("ffhq", "stylegan", "wiki", "text2img", "inpainting")
GROUP_NAMES = {"ffhq": "FFHQ (real)", "stylegan": "StyleGAN (fake)", "wiki": "Wiki (real)",
               "text2img": "Text2img (fake)", "inpainting": "Inpainting (fake)"}
REAL_GROUPS = ("ffhq", "wiki")
# 主圖只畫原本的設定：遮擋（灰階 127）與 strong 平滑。
MAIN_STRENGTHS = ("127", "strong")
STRENGTHS = ("light", "medium", "strong")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 160,
})


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(analyze.DEFAULT_OUT / name)


def _perturbations() -> list[tuple[str, str]]:
    """(perturbation_id, 列標籤)。順序固定：遮擋指定區域、隨機對照、平滑。"""
    rows = [(f"{r}|real|occlude|127", f"{REGION_NAMES[r]}")
            for r in ("eyes", "mouth", "cheeks", "forehead", "skin", "background", "left_half", "right_half")]
    rows += [(f"{r}|ctl|occlude|127", f"{REGION_NAMES[r]} – random control") for r in REGIONS]
    for method in ("frequency", "bilateral"):
        rows += [(f"skin|real|{method}|strong", f"Skin smoothing ({method})"),
                 (f"background|ctl|{method}|strong", f"Background smoothing ({method})")]
    return rows


def _save(fig, name: str, note: str) -> None:
    # 註腳貼在實際內容下緣，避免固定比例的座標軸留下大片空白。
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    fig.text(box.x0 / width, (box.y0 - 0.12) / height, note, ha="left", va="top", fontsize=7.5, color=MUTED)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def delta_heatmap() -> None:
    stats = _read("delta_stats.csv")
    table = stats[stats["group"] == "all"].set_index(["perturbation_id", "model"])["mean_delta"]
    rows = _perturbations()
    values = np.array([[table[pid, m] for m in MODELS] for pid, _ in rows])
    limit = np.abs(values).max()
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    image = ax.imshow(values, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.6 * limit else INK)
    ax.set_xticks(range(len(MODELS)), [MODEL_NAMES[m] for m in MODELS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.tick_params(length=0)
    for edge in ax.spines.values():
        edge.set_visible(False)
    for y in (7.5, 13.5):
        ax.axhline(y, color="white", linewidth=5)
    bar = fig.colorbar(image, ax=ax, shrink=0.5, pad=0.02)
    bar.set_label("Mean change in fake score (+ = more fake)")
    bar.outline.set_visible(False)
    ax.set_title("Mean change in fake score by perturbation, all images", loc="left", pad=28)
    _save(fig, "occlusion_delta_heatmap.png",
          "Probability scale. CNNDetection scores sit near 0, so changes look small here; "
          "see the region-vs-control figure for its logit scale.\n"
          "Skin and background occlusion have no random control (too large to shift without overlap).")


def flip_bars(threshold_id: str) -> None:
    flips = _read("flip_rates.csv")
    flips = flips[(flips["group"] == "all") & (flips["threshold_id"] == threshold_id)]
    table = flips.set_index(["model", "perturbation_id"])
    rows = _perturbations()
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(11, 7), sharey=True, sharex=True)
    for ax, model in zip(axes, MODELS):
        part = table.loc[model].loc[[pid for pid, _ in rows]]
        to_real = part["fake_to_real_rate"].to_numpy() * 100
        to_fake = part["real_to_fake_rate"].to_numpy() * 100
        ax.barh(y, -to_real, height=0.62, color=TOWARD_REAL, label="Judged fake → real")
        ax.barh(y, to_fake, height=0.62, color=TOWARD_FAKE, label="Judged real → fake")
        for i, (a, b) in enumerate(zip(to_real, to_fake)):
            ax.text(-a - 1.5, i, f"{a:.0f}", ha="right", va="center", fontsize=7, color=MUTED)
            ax.text(b + 1.5, i, f"{b:.0f}", ha="left", va="center", fontsize=7, color=MUTED)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_xlim(-128, 128)
        ax.set_xticks([-100, -50, 0, 50, 100], ["100", "50", "0", "50", "100"])
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        n_real, n_fake = int(part["n_pred_real"].median()), int(part["n_pred_fake"].median())
        ax.set_title(f"{MODEL_NAMES[model]}\njudged real ≈{n_real:,} · judged fake ≈{n_fake:,}", fontsize=9)
        ax.set_xlabel("Flip rate (%)")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [label for _, label in rows])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.01))
    fig.suptitle(f"Decision flips after each perturbation ({threshold_id} threshold)", x=0.01, ha="left", y=1.05)
    fig.tight_layout()
    note = ("Each side is a share of the images the model originally judged that way (not the ground-truth label). "
            "Counts shown are the median across rows.")
    # 分母很小時在圖上直接提醒。
    for model in MODELS:
        n_fake = int(table.loc[model, "n_pred_fake"].max())
        if n_fake < 50:
            note += (f"\nCaution: {MODEL_NAMES[model]} judges at most {n_fake} images fake at this threshold, "
                     "so its fake → real bars rest on very few images.")
    _save(fig, f"occlusion_flip_rates_{threshold_id}.png", note)


def _paired_figure(comparisons: list[tuple[str, str, str]], title: str,
                   region_label: str, control_label: str, height: float) -> None:
    """comparisons：(comparison, method, 列標籤)。左欄為兩邊的平均 delta，右欄為差值與 95% CI。"""
    stats = _read("paired_stats.csv")
    stats = stats[stats["strength"].astype(str).isin(MAIN_STRENGTHS)]
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(9.5, height), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    y = np.arange(len(comparisons))
    for (left, right), model in zip(axes, MODELS):
        scale = "logit" if model in analyze.LOGIT_MODELS else "probability"
        part = stats[(stats["model"] == model) & (stats["scale"] == scale)].set_index(["comparison", "method"])
        part = part.loc[[(c, m) for c, m, _ in comparisons]]
        # paired_stats 的平均值已是同一批配對樣本。
        left.hlines(y, part["mean_ctl"], part["mean_real"], color=AXIS, linewidth=2, zorder=1)
        left.scatter(part["mean_real"], y, s=55, color=REGION, label=region_label, zorder=3)
        left.scatter(part["mean_ctl"], y, s=48, marker="D", facecolor="white", edgecolor=CONTROL,
                     linewidth=1.4, label=control_label, zorder=2)
        right.errorbar(part["mean_diff"], y, fmt="o", color=INK, markersize=5, elinewidth=1.6, capsize=3,
                       xerr=[part["mean_diff"] - part["mean_diff_lo"], part["mean_diff_hi"] - part["mean_diff"]])
        for ax in (left, right):
            ax.axvline(0, color=MUTED, linewidth=0.9, linestyle="--")
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.margins(x=0.1)
            ax.tick_params(axis="y", length=0)
        unit = "logit" if scale == "logit" else "probability"
        left.set_title(f"{MODEL_NAMES[model]} — mean change ({unit})", loc="left", fontsize=9)
        right.set_title(f"Difference, 95% CI ({unit})", loc="left", fontsize=9)
        left.set_yticks(y, [label for _, _, label in comparisons])
        left.set_ylim(len(comparisons) - 0.5, -0.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / height))
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1 - 0.2 / height))


def region_vs_control() -> None:
    comparisons = [(r, "occlude", REGION_NAMES[r]) for r in REGIONS]
    _paired_figure(comparisons,
                   "Occluding a face region vs. a random same-shape area", "Face region", "Random control", 8.6)
    _save(plt.gcf(), "occlusion_region_vs_control.png",
          "Difference = region − control, same images. The control is the same mask shifted anywhere in the image "
          "without overlap (it may fall on background or hair).\n"
          "Axes differ between models. SyntheticSight cheeks: mean difference is negative but the median is "
          "slightly positive.")


def smoothing() -> None:
    comparisons = [("skin_vs_background", m, METHOD_NAMES[m].capitalize()) for m in ("frequency", "bilateral")]
    _paired_figure(comparisons,
                   "Smoothing facial skin vs. smoothing background", "Skin", "Background", 6.2)
    _save(plt.gcf(), "occlusion_skin_vs_background.png",
          "Difference = skin − background, same images and blending weights. Original texture and the amount of "
          "detail actually removed differ between the two areas.\nAxes differ between models.")


def group_figure() -> None:
    stats = _read("group_paired_stats.csv")
    stats = stats[stats["strength"].astype(str).isin(MAIN_STRENGTHS)]
    comparisons = [(r, "occlude", REGION_NAMES[r]) for r in REGIONS]
    comparisons += [("skin_vs_background", m, f"Skin vs bg ({m})") for m in ("frequency", "bilateral")]
    y = np.arange(len(comparisons))
    fig, axes = plt.subplots(len(MODELS), len(GROUPS), figsize=(12, 9), sharey=True, sharex="row")
    for row, model in zip(axes, MODELS):
        scale = "logit" if model in analyze.LOGIT_MODELS else "probability"
        part = stats[(stats["model"] == model) & (stats["scale"] == scale)]
        for ax, group in zip(row, GROUPS):
            g = part[part["group"] == group].set_index(["comparison", "method"])
            g = g.loc[[(c, m) for c, m, _ in comparisons]]
            ax.errorbar(g["mean_diff"], y, fmt="o", color=INK, markersize=5, elinewidth=1.4, capsize=2,
                        markerfacecolor="white" if group in REAL_GROUPS else INK,
                        xerr=[g["mean_diff"] - g["mean_diff_lo"], g["mean_diff_hi"] - g["mean_diff"]])
            ax.axvline(0, color=MUTED, linewidth=0.9, linestyle="--")
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.margins(x=0.1)
            ax.tick_params(axis="y", length=0)
            ax.locator_params(axis="x", nbins=4)
        row[0].set_yticks(y, [label for _, _, label in comparisons])
        row[2].set_xlabel(f"{MODEL_NAMES[model]}: difference ({scale} scale)")
    for ax, group in zip(axes[0], GROUPS):
        ax.set_title(GROUP_NAMES[group], fontsize=9)
    axes[0][0].set_ylim(len(comparisons) - 0.5, -0.5)
    fig.suptitle("Region − control difference by image source (95% CI)", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, "occlusion_by_group.png",
          "Exploratory. Hollow = real photos, filled = generated. Each row of panels shares one x-axis. "
          "Inpainting: forehead and smoothing cover only about 82% of images.")


def strength_figure() -> None:
    """各模型 × 濾波：皮膚與背景的平均變化隨強度的走勢，以及兩者的配對差值。"""
    stats = _read("paired_stats.csv")
    stats = stats[stats["comparison"] == "skin_vs_background"]
    x = np.arange(len(STRENGTHS))
    fig, axes = plt.subplots(len(MODELS), 4, figsize=(12, 8), sharex=True)
    for row, model in zip(axes, MODELS):
        scale = "logit" if model in analyze.LOGIT_MODELS else "probability"
        part = stats[(stats["model"] == model) & (stats["scale"] == scale)].set_index(["method", "strength"])
        for column, method in enumerate(("frequency", "bilateral")):
            left, right = row[2 * column], row[2 * column + 1]
            g = part.loc[[(method, s) for s in STRENGTHS]]
            left.plot(x, g["mean_real"], color=REGION, linewidth=2, marker="o", markersize=6, label="Skin")
            left.plot(x, g["mean_ctl"], color=CONTROL, linewidth=2, linestyle="--", marker="D",
                      markersize=5, markerfacecolor="white", label="Background")
            right.errorbar(x, g["mean_diff"], fmt="o-", color=INK, markersize=5, linewidth=1.4, capsize=3,
                           yerr=[g["mean_diff"] - g["mean_diff_lo"], g["mean_diff_hi"] - g["mean_diff"]])
            left.set_title(f"{METHOD_NAMES[method].capitalize()}: mean change", fontsize=9, loc="left")
            right.set_title("Skin − background (95% CI)", fontsize=9, loc="left")
        # 同一模型的兩種濾波共用刻度，才能直接比較。
        row[2].sharey(row[0])
        row[3].sharey(row[1])
        for ax in row:
            ax.axhline(0, color=MUTED, linewidth=0.9, linestyle=":")
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.margins(x=0.12, y=0.12)
            ax.set_xticks(x, STRENGTHS)
            ax.autoscale_view()
        row[0].set_ylabel(f"{MODEL_NAMES[model]}\n({scale} scale)", color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Smoothing strength: facial skin vs. background", x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.975))
    _save(fig, "occlusion_smoothing_strength.png",
          "Same images at all strengths. Light and medium share one filter setting and differ in blend weight "
          "(0.35, 0.65); strong uses a stronger filter and weight 1.0.\n"
          "So the steps are not a single-variable dose. Y-axes differ between models.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    delta_heatmap()
    for threshold_id in ("pilot_youden", "official"):
        flip_bars(threshold_id)
    region_vs_control()
    smoothing()
    group_figure()
    strength_figure()
    print("輸出：", sorted(p.name for p in OUT.glob("occlusion_*.png")))


if __name__ == "__main__":
    main()
