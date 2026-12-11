"""Evaluate matched skin and background smoothing on the formal test split."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, laplace
from scipy.stats import spearmanr
from skimage.color import rgb2gray
import torch

from data.manifest import load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.skin import compute_skin_roi, forehead_mask, measure_skin
from experiments.features.tcav_activations import FILTER_PARAMETERS, digest, read_rows
from experiments.features.tcav_test import CAV_DIR, MANIFEST, WEIGHTS, test_inputs
from experiments.features.tcav_test_controls import match_background_alpha
from experiments.occlusion.roi import CONFIG_PATH, load_config
from models.cnndetection import CNNDetection

OUT = Path("results/tcav_intervention")
FIELDS = ["sample_id", "label", "source", "subset", "status", "skin_pixels", "background_pixels",
          "original_logit", "method", "region", "edited_logit", "delta_logit",
          "laplacian_original", "laplacian_edited", "laplacian_ratio"]


def main():
    torch.set_num_threads(2)
    samples, manifest = test_inputs(MANIFEST, CAV_DIR, WEIGHTS)
    metadata = {r["sample_id"]: r for r in manifest}
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = {"manifest_sha256": digest(MANIFEST), "weights_sha256": digest(WEIGHTS),
             "script_sha256": digest(Path(__file__)), "roi_sha256": digest(CONFIG_PATH),
             "filters": FILTER_PARAMETERS, "split": "test"}
    stamp = json.loads(json.dumps(stamp))
    stamp_path = OUT / "inputs.json"
    output = OUT / "per_image.csv"
    if stamp_path.exists() and json.loads(stamp_path.read_text()) != stamp:
        raise ValueError("Inputs changed. Use a fresh output directory.")
    if output.exists() and not stamp_path.exists():
        raise ValueError("Missing input provenance for existing output")
    stamp_path.write_text(json.dumps(stamp, indent=2) + "\n")
    done = set()
    if output.exists():
        existing = read_rows(output)
        by_id = {}
        for row in existing:
            by_id.setdefault(row["sample_id"], []).append(row)
        if any(len(rows) != (4 if rows[0]["status"] == "ok" else 1) for rows in by_id.values()):
            raise ValueError("Incomplete output sample; inspect and repair before resuming")
        done = set(by_id)
    model = CNNDetection(weights_path=WEIGHTS, device="cpu")
    segmenter = FaceSkinSegmenter()
    config = load_config(CONFIG_PATH)
    write_header = not output.exists()
    with output.open("a", newline="") as stream, torch.inference_mode():
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for index, sample in enumerate(samples, 1):
            if sample.sample_id in done:
                continue
            rgb = load_rgb_image(sample.path)
            roi = compute_skin_roi(rgb, sample.sample_id, config)
            base = {"sample_id": sample.sample_id, "label": sample.label, "source": sample.source,
                    "subset": metadata[sample.sample_id]["subset"]}
            failure = roi.failure_reason if roi.roi_failed else None
            if not failure:
                visible = segmenter.visible_skin(rgb)
                metrics, forehead = measure_skin(rgb, roi, visible)
                mask = (roi.masks["cheeks"] & visible) | forehead
                alpha = np.clip((distance_transform_edt(mask) - 1) / 6, 0, 1)
                if metrics["forehead_laplacian_variance"] is None or np.count_nonzero(alpha > .9) < 300:
                    failure = "insufficient_skin_or_forehead"
            if not failure:
                eligible = roi.masks["background"] & ~visible & ~forehead_mask(roi.landmarks, mask.shape)
                background_alpha = match_background_alpha(alpha, eligible)
                if background_alpha is None:
                    failure = "insufficient_background"
            if failure:
                writer.writerow({**base, "status": failure})
                stream.flush()
                continue

            lum = rgb2gray(rgb).astype(np.float32)
            original_logit = float(model.forward_logits(model.preprocess_tensor(rgb)).item())
            batch = []
            for method in ("frequency", "bilateral"):
                params = FILTER_PARAMETERS[method]["strong"]
                if method == "frequency":
                    fine, coarse = params
                    delta = gaussian_filter(lum, coarse) - gaussian_filter(lum, fine)
                else:
                    delta = cv2.bilateralFilter(lum, *params) - lum
                for region, weights in (("skin", alpha), ("background", background_alpha)):
                    edited = np.clip(np.rint(rgb + 255 * weights[..., None] * delta[..., None]),
                                     0, 255).astype(np.uint8)
                    if np.any(edited[weights == 0] != rgb[weights == 0]):
                        raise ValueError(f"Edit outside mask: {sample.sample_id}")
                    interior = binary_erosion(weights > .9)
                    original_values = laplace(rgb2gray(rgb))[interior]
                    edited_values = laplace(rgb2gray(edited))[interior]
                    before = float(original_values.var())
                    after = float(edited_values.var())
                    logit = float(model.forward_logits(model.preprocess_tensor(edited)).item())
                    batch.append({**base, "status": "ok", "skin_pixels": int((alpha > 0).sum()),
                                  "background_pixels": int((background_alpha > 0).sum()),
                                  "original_logit": original_logit, "method": method, "region": region,
                                  "edited_logit": logit, "delta_logit": logit-original_logit,
                                  "laplacian_original": before, "laplacian_edited": after,
                                  "laplacian_ratio": after/before if before > 0 else ""})
            writer.writerows(batch)
            stream.flush()
            if index % 25 == 0 or index == len(samples):
                print(f"Processed {index}/{len(samples)}", flush=True)


if __name__ == "__main__":
    main()
