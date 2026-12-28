"""Experiments C (Patch Shuffling) and E (2D FFT Frequency Filtering) on Test 2,302."""

from __future__ import annotations

import time
import numpy as np

from common import (
    OUT_DIR,
    compute_group_aucs,
    load_all_images,
    load_models,
    load_test_manifest,
    save_csv,
    score_images,
)


def patch_shuffle_batch(images: np.ndarray, grid: int, seed: int = 2026) -> np.ndarray:
    """Shuffle non-overlapping (256//grid)x(256//grid) patches per image."""
    n, h, w, c = images.shape
    ph, pw = h // grid, w // grid
    out = np.empty_like(images)
    rng = np.random.default_rng(seed + grid * 1000)
    num_patches = grid * grid
    for i in range(n):
        patches = images[i].reshape(grid, ph, grid, pw, c).transpose(0, 2, 1, 3, 4).reshape(num_patches, ph, pw, c)
        perm = rng.permutation(num_patches)
        shuffled = patches[perm].reshape(grid, grid, ph, pw, c).transpose(0, 2, 1, 3, 4).reshape(h, w, c)
        out[i] = shuffled
    return out


def _radial_grid(size: int = 256) -> np.ndarray:
    cy = size // 2
    y, x = np.ogrid[:size, :size]
    return np.sqrt((y - cy) ** 2 + (x - cy) ** 2)


RADIAL = _radial_grid(256)


def fft_filter_batch(images: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    """Fast GPU 2D FFT radial band-pass filter per channel."""
    import torch

    mask_np = ((RADIAL >= r_min) & (RADIAL <= r_max)).astype(np.float32)
    mask = torch.from_numpy(mask_np).to("cuda").view(1, 1, 256, 256)
    keep_dc = r_min == 0.0
    out = np.empty_like(images)
    with torch.inference_mode():
        for start in range(0, len(images), 128):
            b = torch.from_numpy(images[start : start + 128]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2)
            f = torch.fft.fftshift(torch.fft.fft2(b), dim=(-2, -1))
            rec = torch.fft.ifft2(torch.fft.ifftshift(f * mask, dim=(-2, -1))).real
            if not keep_dc:
                rec = rec + 127.0
            rec = torch.clamp(torch.round(rec), 0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            out[start : start + len(rec)] = rec
    return out


def main() -> None:
    t0 = time.time()
    rows = load_test_manifest()
    print(f"Loaded manifest: {len(rows)} rows", flush=True)
    images = load_all_images(rows)
    print(f"Loaded images array {images.shape} in {time.time() - t0:.1f}s", flush=True)
    models = load_models(device="cuda")
    print(f"Loaded all 3 models on CUDA in {time.time() - t0:.1f}s", flush=True)

    conditions: list[tuple[str, str, callable]] = [
        ("baseline", "orig", lambda x: x),
        # Experiment C: Patch Shuffling
        ("patch_shuffle", "patch_2x2", lambda x: patch_shuffle_batch(x, 2)),
        ("patch_shuffle", "patch_4x4", lambda x: patch_shuffle_batch(x, 4)),
        ("patch_shuffle", "patch_8x8", lambda x: patch_shuffle_batch(x, 8)),
        ("patch_shuffle", "patch_16x16", lambda x: patch_shuffle_batch(x, 16)),
        # Experiment E: 2D FFT Low-pass (remove high frequencies)
        ("fft_lowpass", "lp_r16", lambda x: fft_filter_batch(x, 0.0, 16.0)),
        ("fft_lowpass", "lp_r32", lambda x: fft_filter_batch(x, 0.0, 32.0)),
        ("fft_lowpass", "lp_r64", lambda x: fft_filter_batch(x, 0.0, 64.0)),
        # Experiment E: 2D FFT High-pass (remove low frequencies / structure)
        ("fft_highpass", "hp_r16", lambda x: fft_filter_batch(x, 16.0, 200.0)),
        ("fft_highpass", "hp_r32", lambda x: fft_filter_batch(x, 32.0, 200.0)),
        ("fft_highpass", "hp_r64", lambda x: fft_filter_batch(x, 64.0, 200.0)),
        # Experiment E: Mid-band control (16..48)
        ("fft_bandpass", "band_mid_16_48", lambda x: fft_filter_batch(x, 16.0, 48.0)),
    ]

    metric_rows = []
    score_store: dict[str, np.ndarray] = {}

    for group, cond_name, transform_fn in conditions:
        tc = time.time()
        mod_images = transform_fn(images)
        for mname, detector in models.items():
            logits, probs = score_images(mname, detector, mod_images)
            score_store[f"{cond_name}__{mname}__logit"] = logits
            score_store[f"{cond_name}__{mname}__prob"] = probs
            aucs = compute_group_aucs(rows, logits)
            rec = {
                "group": group,
                "condition": cond_name,
                "model": mname,
                "auc_stylegan": round(aucs["ffhq vs stylegan"], 6),
                "auc_text2img": round(aucs["wiki vs text2img"], 6),
                "auc_inpainting": round(aucs["wiki vs inpainting"], 6),
                "auc_all": round(aucs["all"], 6),
                "mean_prob": round(float(probs.mean()), 6),
                "mean_logit": round(float(logits.mean()), 6),
            }
            metric_rows.append(rec)
        print(
            f"[{cond_name}] done in {time.time() - tc:.1f}s | "
            + " | ".join(
                f"{r['model']}: SG={r['auc_stylegan']:.3f}, T2I={r['auc_text2img']:.3f}, INP={r['auc_inpainting']:.3f}"
                for r in metric_rows[-3:]
            ),
            flush=True,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_csv(OUT_DIR / "patch_fft_metrics.csv", metric_rows)
    np.savez_compressed(OUT_DIR / "patch_fft_scores.npz", **score_store)
    print(f"ALL DONE in {time.time() - t0:.1f}s -> {OUT_DIR / 'patch_fft_metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
