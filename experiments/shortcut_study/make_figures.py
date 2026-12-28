"""Generate publication-quality summary figures for Experiments B, C, D, and E."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import OUT_DIR


FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_LABELS = {
    "cnndetection": "CNNDetection (ResNet-50)",
    "syntheticsight": "SyntheticSight (ResNet-50)",
    "univfd": "UnivFD (CLIP ViT-L/14)",
}
MODEL_COLORS = {
    "cnndetection": "#d95f02",
    "syntheticsight": "#7570b3",
    "univfd": "#1b9e77",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_patch_and_fft() -> None:
    rows = read_csv(OUT_DIR / "patch_fft_metrics.csv")
    by_cm = {(r["condition"], r["model"]): r for r in rows}

    # 1. Patch Shuffling Figure
    conds = ["orig", "patch_2x2", "patch_4x4", "patch_8x8", "patch_16x16"]
    xlabels = ["Orig\n(256px)", "2×2\n(128px)", "4×4\n(64px)", "8×8\n(32px)", "16×16\n(16px)"]
    comps = [("auc_stylegan", "FFHQ vs StyleGAN"), ("auc_text2img", "Wiki vs Text2Img"), ("auc_inpainting", "Wiki vs Inpainting")]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax, (col, title) in zip(axes, comps):
        ax.axhline(0.5, color="#888888", ls="--", lw=1, alpha=0.8)
        for m in ("cnndetection", "syntheticsight", "univfd"):
            ys = [float(by_cm[(c, m)][col]) for c in conds]
            ax.plot(range(len(conds)), ys, marker="o", lw=2.2, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(xlabels, fontsize=9)
        ax.set_ylim(0.22, 1.05)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("ROC-AUC (Test 2,302)", fontsize=10)
    axes[2].legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.suptitle("Exp C: Patch Shuffling — Local Texture Shortcut (CNN) vs. Global Structure (CLIP ViT)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_c_patch_shuffling.png", dpi=180)
    plt.close(fig)

    # 2. 2D FFT Low-pass & High-pass Figure
    lp_conds = ["lp_r16", "lp_r32", "lp_r64", "orig"]
    lp_labels = ["LP r≤16", "LP r≤32", "LP r≤64", "Full (Orig)"]
    hp_conds = ["hp_r16", "hp_r32", "hp_r64", "band_mid_16_48"]
    hp_labels = ["HP r≥16", "HP r≥32", "HP r≥64", "Mid 16–48"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharey=True)
    for row_idx, (c_list, lbls, row_title) in enumerate([(lp_conds, lp_labels, "Low-Pass (Keep r ≤ R)"), (hp_conds, hp_labels, "High-Pass / Mid-Band")]):
        for col_idx, (col, title) in enumerate(comps):
            ax = axes[row_idx, col_idx]
            ax.axhline(0.5, color="#888888", ls="--", lw=1, alpha=0.8)
            for m in ("cnndetection", "syntheticsight", "univfd"):
                ys = [float(by_cm[(c, m)][col]) for c in c_list]
                ax.plot(range(len(c_list)), ys, marker="s", lw=2.2, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
            if row_idx == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xticks(range(len(c_list)))
            ax.set_xticklabels(lbls, fontsize=9)
            ax.set_ylim(0.32, 1.05)
            ax.grid(alpha=0.25)
        axes[row_idx, 0].set_ylabel(f"{row_title}\nROC-AUC", fontsize=9.5)
    axes[0, 2].legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle("Exp E: 2D FFT Frequency Ablation Across Three Detectors (Test 2,302)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_e_fft_frequency.png", dpi=180)
    plt.close(fig)


def plot_face_bg_swap() -> None:
    rows = read_csv(OUT_DIR / "face_bg_swap_metrics.csv")
    by_cm = {(r["comparison"], r["model"]): r for r in rows}
    comps = ["ffhq vs stylegan", "wiki vs text2img", "wiki vs inpainting"]
    models = ["cnndetection", "syntheticsight", "univfd"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    x = np.arange(len(models))
    w = 0.25
    for ax, comp in zip(axes, comps):
        ax.axhline(0.5, color="#888888", ls="--", lw=1, alpha=0.8)
        face_vals = [float(by_cm[(comp, m)]["auc_face_only"]) for m in models]
        bg_vals = [float(by_cm[(comp, m)]["auc_bg_only"]) for m in models]
        full_vals = [float(by_cm[(comp, m)]["auc_seam_full"]) for m in models]
        b1 = ax.bar(x - w, face_vals, width=w, label="Face Only (FakeF + RealBG)", color="#2b8cbe")
        b2 = ax.bar(x, bg_vals, width=w, label="Non-Face/BG Only (RealF + FakeBG)", color="#e34a33")
        b3 = ax.bar(x + w, full_vals, width=w, label="Both Fake (Seam Control)", color="#636363", alpha=0.75)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_title(comp, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["CNNDet\n(ResNet)", "SynthSight\n(ResNet)", "UnivFD\n(CLIP ViT)"], fontsize=9)
        ax.set_ylim(0.35, 1.08)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("ROC-AUC vs. Same-Seam Real Control", fontsize=10)
    axes[0].legend(loc="upper left", fontsize=8, frameon=True)
    fig.suptitle("Exp B: 2×2 Face vs. Non-Face/Background Causal Swap (Same-Seam Controlled)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_b_face_bg_swap.png", dpi=180)
    plt.close(fig)


def plot_cka_and_probes() -> None:
    cka_rows = read_csv(OUT_DIR / "cka_matrix.csv")
    layers = [r["layer"] for r in cka_rows]
    mat = np.array([[float(r[c]) for c in layers] for r in cka_rows])

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(mat, cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(layers)))
    ax.set_yticks(range(len(layers)))
    ax.set_xticklabels(layers, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(layers, fontsize=8.5)
    for i in range(len(layers)):
        for j in range(len(layers)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.55 else "black", fontsize=7)
    # Draw architecture divider lines
    for pos in (3.5, 8.5):
        ax.axhline(pos, color="cyan", lw=1.5)
        ax.axvline(pos, color="cyan", lw=1.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Linear CKA Similarity")
    ax.set_title("Exp D1: Cross-Architecture Linear CKA Matrix (Test 2,302)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_d_cka_matrix.png", dpi=180)
    plt.close(fig)

    probe_rows = read_csv(OUT_DIR / "layer_probes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), sharey=False)
    x = np.arange(len(probe_rows))
    xlbl = [r["layer"] for r in probe_rows]

    # Left: Fake detection linear separability per layer
    ax = axes[0]
    for col, lbl, color in [
        ("auc_stylegan", "FFHQ vs StyleGAN (AUC)", "#1b9e77"),
        ("auc_text2img", "Wiki vs Text2Img (AUC)", "#d95f02"),
        ("auc_inpainting", "Wiki vs Inpainting (AUC)", "#7570b3"),
    ]:
        ax.plot(x, [float(r[col]) for r in probe_rows], marker="o", lw=2, label=lbl, color=color)
    for pos in (3.5, 8.5):
        ax.axvline(pos, color="#888888", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel("5-Fold GroupKFold OOF ROC-AUC")
    ax.set_title("Fake-vs-Real Linear Separability by Layer", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # Right: Shortcut / Confound encoding per layer
    ax = axes[1]
    for col, lbl, color in [
        ("auc_real_source_ffhq_vs_wiki", "Real Source: FFHQ vs Wiki (AUC)", "#e7298a"),
        ("auc_pose_frontal", "Frontal Pose pose_ok_15 (AUC)", "#66a61e"),
        ("r2_sharpness_log_lap", "Sharpness ln(Laplacian) (R²)", "#e6ab02"),
    ]:
        ax.plot(x, [float(r[col]) for r in probe_rows], marker="s", lw=2, label=lbl, color=color)
    for pos in (3.5, 8.5):
        ax.axvline(pos, color="#888888", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.03)
    ax.set_ylabel("5-Fold GroupKFold OOF Score (AUC or R²)")
    ax.set_title("Confound / Shortcut Encoding by Layer", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    fig.suptitle("Exp D2: Layer-Wise Linear Probes Across CNNDetection, SyntheticSight & UnivFD", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_d_layer_probes.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_patch_and_fft()
    plot_face_bg_swap()
    plot_cka_and_probes()
    print(f"Saved all 4 figures to {FIG_DIR}", flush=True)
