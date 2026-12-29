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
from matplotlib.ticker import MaxNLocator

from experiments.occlusion import analyze

OUT = analyze.ROOT / "docs" / "figures"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TOWARD_REAL, TOWARD_FAKE, REGION, CONTROL = "#257de0", "#ec4647", "#f47230", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("real_fake", [TOWARD_REAL, "#efefef", TOWARD_FAKE])

MODELS = ("cnndetection", "syntheticsight", "univfd")
MODEL_NAMES = {"cnndetection": "CNNDetection", "syntheticsight": "SyntheticSight", "univfd": "UnivFD"}
REGIONS = ("eyes", "mouth", "nose", "cheeks", "forehead", "left_half", "right_half")
REGION_NAMES = {"eyes": "Eyes", "mouth": "Mouth", "nose": "Nose", "cheeks": "Cheeks", "forehead": "Forehead",
                "skin": "Skin", "background": "Background", "left_half": "Left half", "right_half": "Right half"}
FILL_NAMES = {"127": "Gray", "blur12": "Blur", "ring": "Mean colour", "inpaint": "Inpaint"}
GROUPS = ("ffhq", "stylegan", "wiki", "text2img", "inpainting")
GROUP_NAMES = {"ffhq": "FFHQ (real)", "stylegan": "StyleGAN (fake)", "wiki": "Wiki (real)",
               "text2img": "Text2img (fake)", "inpainting": "Inpainting (fake)"}
REAL_GROUPS = ("ffhq", "wiki")
# 逐模型與分組的圖只畫灰階遮擋與 strong 平滑；四種填法的比較另有兩張圖。
MAIN_STRENGTHS = ("127", "strong")
STRENGTHS = ("light", "medium", "strong")
# (顏色, 標記)，順序同 FILL_NAMES；標記不同，不只靠顏色分辨。
FILL_STYLES = (("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"), ("#4a3aa7", "D"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 160,
})


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(analyze.DEFAULT_OUT / name, dtype={"strength": str})


def _points(frame: pd.DataFrame, columns: list[str], mask=None) -> pd.DataFrame:
    """把機率尺度的欄位換成百分點（滿分 100）；logit 列維持原值。"""
    frame = frame.copy()
    mask = frame["scale"] == "probability" if mask is None and "scale" in frame else slice(None)
    frame.loc[mask, columns] *= 100
    return frame


DIFF_COLUMNS = ["mean_a", "mean_b", "mean_diff", "mean_diff_lo", "mean_diff_hi"]


def _perturbations() -> list[tuple[str, str]]:
    """(perturbation_id, 列標籤)。順序固定：遮擋指定區域、隨機對照、平滑。"""
    rows = [(f"{r}|real|occlude|127", f"{REGION_NAMES[r]}")
            for r in (*REGIONS, "skin", "background")]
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
    table = stats[stats["group"] == "all"].set_index(["perturbation_id", "model"])["mean_delta"] * 100
    rows = _perturbations()
    values = np.array([[table[pid, m] for m in MODELS] for pid, _ in rows])
    limit = np.abs(values).max()
    fig, ax = plt.subplots(figsize=(7.2, 8.2))
    image = ax.imshow(values, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.6 * limit else INK)
    ax.set_xticks(range(len(MODELS)), [MODEL_NAMES[m] for m in MODELS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.tick_params(length=0)
    for edge in ax.spines.values():
        edge.set_visible(False)
    for y in (8.5, 15.5):
        ax.axhline(y, color="white", linewidth=5)
    bar = fig.colorbar(image, ax=ax, shrink=0.5, pad=0.02)
    bar.set_label("Mean change in fake score, points of 100 (+ = more fake)")
    bar.outline.set_visible(False)
    ax.set_title("Mean change in fake score by perturbation, all images", loc="left", pad=28)
    _save(fig, "occlusion_delta_heatmap.png",
          "Points out of 100. CNNDetection scores sit near 0, so changes look small here; "
          "see its own region-vs-control figure for the logit scale.\n"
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


SPLIT_CELLS = ((None, None, "All images"), ("real", True, "Real photo\njudged correctly"),
               ("real", False, "Real photo\njudged wrong"), ("fake", True, "Generated\njudged correctly"),
               ("fake", False, "Generated\njudged wrong"))


def split_figure(model: str) -> None:
    """單一模型的 B、C：全部照片與判對／判錯 × 真／假。橘點為實驗組、菱形為對照，右側數字為差值。"""
    scale = "logit" if model in analyze.LOGIT_MODELS else "probability"
    everything = _read("paired_stats.csv")
    everything = everything[everything["strength"].isin(MAIN_STRENGTHS) & (everything["contrast"] == "real-ctl")]
    split = _read("correct_split_stats.csv")
    comparisons = [(r, "occlude", REGION_NAMES[r]) for r in REGIONS]
    comparisons += [("skin_vs_background", m, f"Skin vs bg ({m})") for m in ("frequency", "bilateral")]
    keys = [(c, m) for c, m, _ in comparisons]
    y = np.arange(len(comparisons))
    fig, axes = plt.subplots(1, len(SPLIT_CELLS), figsize=(15, 5.4), sharey=True, sharex=True)
    for ax, (truth, ok, title) in zip(axes, SPLIT_CELLS):
        part = everything if truth is None else split[(split["truth"] == truth) & (split["correct"] == ok)]
        part = _points(part[(part["model"] == model) & (part["scale"] == scale)], DIFF_COLUMNS)
        part = part.set_index(["comparison", "method"]).loc[keys]
        ax.hlines(y, part["mean_b"], part["mean_a"], color=AXIS, linewidth=2, zorder=1)
        ax.scatter(part["mean_a"], y, s=55, color=REGION, label="Face region / skin", zorder=3)
        ax.scatter(part["mean_b"], y, s=44, marker="D", facecolor="white", edgecolor=CONTROL, linewidth=1.4,
                   label="Control (random area / background)", zorder=2)
        for i, row in enumerate(part.itertuples()):
            star = "*" if row.mean_diff_lo <= 0 <= row.mean_diff_hi else ""
            ax.text(1.02, i, f"{row.mean_diff:+.1f}{star}", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=8)
        ax.axvline(0, color=MUTED, linewidth=0.9, linestyle="--")
        ax.axhline(len(REGIONS) - 0.5, color=AXIS, linewidth=0.8)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.margins(x=0.08)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{title}\nn ≈ {int(part['n'].median()):,}", fontsize=9)
    axes[0].set_yticks(y, [label for _, _, label in comparisons])
    axes[0].set_ylim(len(comparisons) - 0.5, -0.5)
    unit = "logit" if scale == "logit" else "points of 100"
    fig.supxlabel(f"Mean change in fake score ({unit}); right = more fake", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"{MODEL_NAMES[model]}: region vs. control, split by whether the original was judged correctly",
                 x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 0.98, 0.92), w_pad=3.2)
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 0.97))
    _save(fig, f"occlusion_split_{model}.png",
          "Number at the right of each row = orange − diamond (* = 95% CI includes 0). Correct / wrong uses the "
          "pilot_youden threshold; strong smoothing only.\n"
          "Compare the sign across panels, not the size: how far a score can move depends on where it started.")


def group_figure() -> None:
    stats = _points(_read("group_paired_stats.csv"), DIFF_COLUMNS)
    stats = stats[stats["strength"].isin(MAIN_STRENGTHS)]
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
        unit = "logit" if scale == "logit" else "points of 100"
        row[2].set_xlabel(f"{MODEL_NAMES[model]}: difference ({unit})")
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
    stats = _points(_read("paired_stats.csv"), DIFF_COLUMNS)
    stats = stats[stats["comparison"] == "skin_vs_background"]
    x = np.arange(len(STRENGTHS))
    fig, axes = plt.subplots(len(MODELS), 4, figsize=(12, 8), sharex=True)
    for row, model in zip(axes, MODELS):
        scale = "logit" if model in analyze.LOGIT_MODELS else "probability"
        part = stats[(stats["model"] == model) & (stats["scale"] == scale)].set_index(["method", "strength"])
        for column, method in enumerate(("frequency", "bilateral")):
            left, right = row[2 * column], row[2 * column + 1]
            g = part.loc[[(method, s) for s in STRENGTHS]]
            left.plot(x, g["mean_a"], color=REGION, linewidth=2, marker="o", markersize=6, label="Skin")
            left.plot(x, g["mean_b"], color=CONTROL, linewidth=2, linestyle="--", marker="D",
                      markersize=5, markerfacecolor="white", label="Background")
            right.errorbar(x, g["mean_diff"], fmt="o-", color=INK, markersize=5, linewidth=1.4, capsize=3,
                           yerr=[g["mean_diff"] - g["mean_diff_lo"], g["mean_diff_hi"] - g["mean_diff"]])
            left.set_title(f"{method.capitalize()}: mean change", fontsize=9, loc="left")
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
        unit = "logit" if scale == "logit" else "points of 100"
        row[0].set_ylabel(f"{MODEL_NAMES[model]}\n({unit})", color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Smoothing strength: facial skin vs. background", x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.975))
    _save(fig, "occlusion_smoothing_strength.png",
          "Same images at all strengths. Light and medium share one filter setting and differ in blend weight "
          "(0.35, 0.65); strong uses a stronger filter and weight 1.0.\n"
          "So the steps are not a single-variable dose. Y-axes differ between models.")


def change_by_group() -> None:
    """各模型 × 來源分組的平均分數變化（未扣對照），單位為百分點。"""
    stats = _read("delta_stats.csv")
    stats = stats[stats["group"].isin(GROUPS)]
    rows = [(pid, label) for pid, label in _perturbations() if "random control" not in label]
    columns = ("ffhq", "wiki", "stylegan", "text2img", "inpainting")  # 真圖兩組在左
    tables = {m: stats[stats["model"] == m].pivot(index="perturbation_id", columns="group", values="mean_delta")
              .loc[[pid for pid, _ in rows], list(columns)].to_numpy() * 100 for m in MODELS}
    limit = max(np.abs(v).max() for v in tables.values())
    fig, axes = plt.subplots(1, len(MODELS), figsize=(14, 6.2), sharey=True)
    for ax, model in zip(axes, MODELS):
        ax.imshow(tables[model], cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
        for (i, j), v in np.ndenumerate(tables[model]):
            ax.text(j, i, "0" if round(v) == 0 else f"{v:+.0f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 * limit else INK)
        ax.set_xticks(range(len(columns)), [GROUP_NAMES[g].replace(" (", "\n(") for g in columns], fontsize=8)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_title(MODEL_NAMES[model], pad=10)
        ax.axvline(1.5, color=INK, linewidth=2)
        for y in (8.5, 10.5):
            ax.axhline(y, color="white", linewidth=5)
        for edge in ax.spines.values():
            edge.set_visible(False)
    axes[0].set_yticks(range(len(rows)), [label for _, label in rows])
    fig.suptitle("Mean change in fake score by image source (points out of 100)", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, "occlusion_change_by_group.png",
          "Red = more fake, blue = more real. Left of the black line: real photos; right: generated. Not adjusted "
          "for random controls.\nCNNDetection scores mostly sit near 0, so small numbers do not mean no response. "
          "How far a score can move depends on where it started.")


def _model_scale(stats: pd.DataFrame, model: str) -> tuple[pd.DataFrame, str]:
    """取該模型的主要尺度，回傳 (資料, 單位)。"""
    scale = "logit" if model in analyze.LOGIT_MODELS else "probability"
    part = stats[(stats["model"] == model) & (stats["scale"] == scale)]
    return part, "logit" if scale == "logit" else "points of 100"


def fill_change_figure() -> None:
    """同一部位換四種填法，分數往哪邊移動、移動多少。"""
    stats = _points(_read("paired_stats.csv"), DIFF_COLUMNS)
    stats = stats[(stats["method"] == "occlude") & (stats["contrast"] == "real-ctl")]
    y = np.arange(len(REGIONS))
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4.4), sharey=True)
    for ax, model in zip(axes, MODELS):
        part, unit = _model_scale(stats, model)
        table = part.pivot(index="comparison", columns="strength", values="mean_a").loc[list(REGIONS)]
        ax.hlines(y[:-1] + 0.5, 0, 1, transform=ax.get_yaxis_transform(), color=GRID, linewidth=0.6, zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        for (fill, name), (color, marker), shift in zip(FILL_NAMES.items(), FILL_STYLES, (-0.21, -0.07, 0.07, 0.21)):
            ax.scatter(table[fill], y + shift, s=52, color=color, marker=marker, edgecolor="white", linewidth=0.8,
                       label=name, zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.9, linestyle="--")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(MODEL_NAMES[model], fontsize=10)
        ax.set_xlabel(f"Mean change ({unit})")
    axes[0].set_yticks(y, [REGION_NAMES[r] for r in REGIONS])
    axes[0].set_ylim(len(REGIONS) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Change in fake score when the same region is covered four ways", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.945))
    _save(fig, "occlusion_fill_change.png",
          "Right = more fake, left = more real. Not adjusted for random controls. X-axes differ between models.")


def fill_magnitude_figure() -> None:
    """各填法下，遮部位的變動幅度是否大於遮任意隨機位置。"""
    stats = _points(_read("magnitude_stats.csv"), DIFF_COLUMNS)
    stats = stats[(stats["method"] == "occlude") & (stats["contrast"] == "real-ctl")]
    y = np.arange(len(REGIONS))
    fig, axes = plt.subplots(len(MODELS), len(FILL_NAMES), figsize=(12, 8.4), sharey=True, sharex="row")
    for row, model in zip(axes, MODELS):
        part, unit = _model_scale(stats, model)
        for ax, (fill, name) in zip(row, FILL_NAMES.items()):
            g = part[part["strength"] == fill].set_index("comparison").loc[list(REGIONS)]
            colors = np.where(g["mean_diff_lo"] > 0, REGION, np.where(g["mean_diff_hi"] < 0, TOWARD_REAL, AXIS))
            ax.hlines(y, g["mean_diff_lo"], g["mean_diff_hi"], color=colors, linewidth=2)
            ax.scatter(g["mean_diff"], y, color=colors, s=34, zorder=3)
            ax.axvline(0, color=MUTED, linewidth=0.9, linestyle="--")
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            if model == MODELS[0]:
                ax.set_title(name, fontsize=10)
        row[0].set_yticks(y, [REGION_NAMES[r] for r in REGIONS])
        row[0].set_ylabel(MODEL_NAMES[model], color=INK)
        row[0].set_xlabel(f"Difference ({unit})")
    axes[0][0].set_ylim(len(REGIONS) - 0.5, -0.5)
    fig.suptitle("Size of score change: region minus random position (95% CI)", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, "occlusion_fill_magnitude.png",
          "Orange = covering the region moves the score more than covering a random position; blue = less; "
          "gray = CI includes 0.\nEach row of panels shares one x-axis.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    delta_heatmap()
    for threshold_id in ("pilot_youden", "official"):
        flip_bars(threshold_id)
    for model in MODELS:
        split_figure(model)
    group_figure()
    strength_figure()
    change_by_group()
    fill_change_figure()
    fill_magnitude_figure()
    print("輸出：", sorted(p.name for p in OUT.glob("occlusion_*.png")))


if __name__ == "__main__":
    main()
