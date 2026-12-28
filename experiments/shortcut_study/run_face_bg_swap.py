"""Experiment B: 2x2 Face vs. Background Swap (with same-class seam controls) on Test 2,302."""

from __future__ import annotations

import time
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from common import (
    OUT_DIR,
    load_all_images,
    load_models,
    load_test_manifest,
    save_csv,
    score_images,
)
from experiments.occlusion.roi import build_masks, detect_face, load_config


def compute_face_masks(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute roi_v1 non-background face masks on CUDA. Returns (valid_bool, alpha_masks float32)."""
    cfg = load_config()
    cfg["landmarks"]["device"] = "cuda"
    n = len(images)
    valid = np.zeros(n, dtype=bool)
    alphas = np.zeros((n, 256, 256), dtype=np.float32)
    t0 = time.time()
    for i in range(n):
        lm, _, _, reason = detect_face(images[i], cfg)
        if not reason and lm is not None:
            masks = build_masks(lm, cfg, 256, 256)
            face = (~masks["background"]).astype(np.float32)
            alphas[i] = gaussian_filter(face, sigma=2.0)
            valid[i] = True
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f"roi masks {i + 1}/{n} (valid={valid[: i + 1].sum()}, {time.time() - t0:.1f}s)", flush=True)
    return valid, alphas


def blend_pair(fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[:, :, None]
    out = fg.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def main() -> None:
    t0 = time.time()
    rows = load_test_manifest()
    images = load_all_images(rows)
    valid, alphas = compute_face_masks(images)
    models = load_models(device="cuda")

    subs = np.array([r["subset"] for r in rows])
    rng = np.random.default_rng(2026)

    groups = [
        ("ffhq vs stylegan", "ffhq", "stylegan"),
        ("wiki vs text2img", "wiki", "text2img"),
        ("wiki vs inpainting", "wiki", "inpainting"),
    ]

    summary_rows = []

    for comp_name, real_sub, fake_sub in groups:
        real_idx = np.where((subs == real_sub) & valid)[0]
        fake_idx = np.where((subs == fake_sub) & valid)[0]

        if comp_name == "wiki vs inpainting":
            # Use exact paired wiki <-> inpainting samples!
            w_map = {rows[i]["pair_id"]: i for i in real_idx}
            f_map = {rows[i]["pair_id"]: i for i in fake_idx}
            shared = sorted(set(w_map) & set(f_map))
            r_list = np.array([w_map[p] for p in shared])
            f_list = np.array([f_map[p] for p in shared])
        else:
            m = min(len(real_idx), len(fake_idx))
            r_list = rng.permutation(real_idx)[:m]
            f_list = rng.permutation(fake_idx)[:m]

        n_pairs = len(r_list)
        # Cyclic shift by 1 for same-class cross-image seam control
        r_bg_ctrl = np.roll(r_list, 1)
        f_bg_ctrl = np.roll(f_list, 1)

        cond_imgs: dict[str, np.ndarray] = {
            "real_orig": images[r_list],
            "fake_orig": images[f_list],
            "realF_realBG": np.stack([blend_pair(images[r_list[i]], images[r_bg_ctrl[i]], alphas[r_list[i]]) for i in range(n_pairs)]),
            "fakeF_realBG": np.stack([blend_pair(images[f_list[i]], images[r_list[i]], alphas[f_list[i]]) for i in range(n_pairs)]),
            "realF_fakeBG": np.stack([blend_pair(images[r_list[i]], images[f_list[i]], alphas[r_list[i]]) for i in range(n_pairs)]),
            "fakeF_fakeBG": np.stack([blend_pair(images[f_list[i]], images[f_bg_ctrl[i]], alphas[f_list[i]]) for i in range(n_pairs)]),
        }

        for mname, detector in models.items():
            logits_map: dict[str, np.ndarray] = {}
            probs_map: dict[str, np.ndarray] = {}
            for cname, arr in cond_imgs.items():
                lg, pr = score_images(mname, detector, arr)
                logits_map[cname] = lg
                probs_map[cname] = pr

            y_bin = np.concatenate([np.zeros(n_pairs, dtype=int), np.ones(n_pairs, dtype=int)])
            auc_orig = float(roc_auc_score(y_bin, np.concatenate([logits_map["real_orig"], logits_map["fake_orig"]])))
            auc_seam_full = float(roc_auc_score(y_bin, np.concatenate([logits_map["realF_realBG"], logits_map["fakeF_fakeBG"]])))
            # Face-only effect (controlling BG=Real & seam):
            auc_face_only = float(roc_auc_score(y_bin, np.concatenate([logits_map["realF_realBG"], logits_map["fakeF_realBG"]])))
            # BG-only effect (controlling Face=Real & seam):
            auc_bg_only = float(roc_auc_score(y_bin, np.concatenate([logits_map["realF_realBG"], logits_map["realF_fakeBG"]])))
            # Face-vs-BG head-to-head (FakeFace+RealBG vs RealFace+FakeBG; >0.5 means Face dominates, <0.5 means BG dominates):
            auc_face_vs_bg = float(roc_auc_score(y_bin, np.concatenate([logits_map["realF_fakeBG"], logits_map["fakeF_realBG"]])))

            rec = {
                "comparison": comp_name,
                "model": mname,
                "n_pairs": n_pairs,
                "auc_orig": round(auc_orig, 4),
                "auc_seam_full": round(auc_seam_full, 4),
                "auc_face_only": round(auc_face_only, 4),
                "auc_bg_only": round(auc_bg_only, 4),
                "auc_face_vs_bg": round(auc_face_vs_bg, 4),
                "mean_prob_real_orig": round(float(probs_map["real_orig"].mean()), 4),
                "mean_prob_fake_orig": round(float(probs_map["fake_orig"].mean()), 4),
                "mean_prob_realF_realBG": round(float(probs_map["realF_realBG"].mean()), 4),
                "mean_prob_fakeF_realBG": round(float(probs_map["fakeF_realBG"].mean()), 4),
                "mean_prob_realF_fakeBG": round(float(probs_map["realF_fakeBG"].mean()), 4),
                "mean_prob_fakeF_fakeBG": round(float(probs_map["fakeF_fakeBG"].mean()), 4),
                "mean_logit_realF_realBG": round(float(logits_map["realF_realBG"].mean()), 4),
                "mean_logit_fakeF_realBG": round(float(logits_map["fakeF_realBG"].mean()), 4),
                "mean_logit_realF_fakeBG": round(float(logits_map["realF_fakeBG"].mean()), 4),
                "mean_logit_fakeF_fakeBG": round(float(logits_map["fakeF_fakeBG"].mean()), 4),
            }
            summary_rows.append(rec)
            print(
                f"[{comp_name} | {mname}] n={n_pairs} | orig={auc_orig:.3f} seamFull={auc_seam_full:.3f} | "
                f"FaceOnly={auc_face_only:.3f} BGOnly={auc_bg_only:.3f} FaceVsBG={auc_face_vs_bg:.3f}",
                flush=True,
            )

    save_csv(OUT_DIR / "face_bg_swap_metrics.csv", summary_rows)
    print(f"ALL DONE in {time.time() - t0:.1f}s -> {OUT_DIR / 'face_bg_swap_metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
