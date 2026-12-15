"""Fit pilot-only paired label permutations and matched background CAVs."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.color import rgb2gray
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter, MODEL_PATH
from experiments.features.skin import compute_skin_roi, forehead_mask, measure_skin
from experiments.features.tcav_activations import FILTER_PARAMETERS, MANIFEST, digest, read_rows
from experiments.features.tcav_compare import fit, write_csv
from experiments.features.tcav_test import CAV_DIR, LAYERS, OUTPUT, WEIGHTS, frozen_inputs, save_npz
from experiments.occlusion.roi import CONFIG_PATH, load_config
from models.cnndetection import CNNDetection

PERMUTATIONS = 199
SEED = 20261205


def control_inputs(args, method="frequency"):
    frozen = frozen_inputs(args.cav_dir)
    extraction = json.loads((args.cav_dir / "extraction_inputs.json").read_text())
    if digest(MANIFEST) != extraction["files"][str(MANIFEST)]:
        raise ValueError("Pilot manifest differs from the frozen CAV inputs")
    if digest(args.weights) != extraction["files"][str(WEIGHTS)]:
        raise ValueError("Weights differ from the frozen CAV inputs")
    rows = [row for row in read_rows(args.cav_dir / "split.csv") if row["train_mixed"] == "True"]
    if not rows or any(row["split"] != "train" or row["eligible"] != "True" for row in rows):
        raise ValueError("Invalid pilot training membership")
    cache_files = [args.cav_dir / "activations" / f"{row['sample_id']}.npz" for row in rows]
    layers = LAYERS if method == "frequency" else ("layer2",)
    originals, smoothed = {layer: [] for layer in layers}, {layer: [] for layer in layers}
    mask_sizes = []
    for path in cache_files:
        with np.load(path, allow_pickle=False) as archive:
            mask_sizes.append(int(archive["mask_pixels"]))
            for layer in layers:
                originals[layer].append(archive[f"{layer}_original"])
                smoothed[layer].append(archive[f"{layer}_{method}_strong"])
    skin = {layer: as_pairs(np.stack(originals[layer]), np.stack(smoothed[layer])) for layer in layers}
    provenance = {
        "cav_index_sha256": digest(args.cav_dir / "cav_index.json"),
        "pilot_manifest_sha256": digest(MANIFEST),
        "activation_cache_sha256_by_id": {row["sample_id"]: digest(path)
                                          for row, path in zip(rows, cache_files)},
        "controls_script_sha256": digest(Path(__file__)),
        "train_pairs": len(rows),
        "l2": frozen["l2"],
        "epochs": frozen["epochs"],
        "filter": method,
        "torch": str(torch.__version__),
    }
    return rows, skin, mask_sizes, extraction, provenance


def as_pairs(original, edited):
    """Store original/strong in the same positions used by the pilot LR."""
    data = np.zeros((len(original), 4, original.shape[1]), dtype=np.float32)
    data[:, 0] = original
    data[:, 3] = edited
    return data


def fit_null(args, rows, skin, provenance):
    groups, inverse = np.unique([row["group"] for row in rows], return_inverse=True)
    rng = np.random.default_rng(args.seed)
    flips = rng.integers(2, size=(args.permutations, len(groups)), dtype=np.int8)
    indices = np.arange(len(rows))
    vectors = {}
    for layer, data in skin.items():
        layer_vectors = []
        for i, mask in enumerate(flips[:, inverse].astype(bool), start=1):
            permuted = data.copy()
            permuted[mask] = permuted[mask][:, [3, 1, 2, 0]]
            cav, _, _, _ = fit(permuted, indices, l2=provenance["l2"], epochs=provenance["epochs"])
            layer_vectors.append(cav)
            if i % 50 == 0 or i == args.permutations:
                print(f"Paired label permutations {layer}: {i}/{args.permutations}", flush=True)
        vectors[layer] = np.stack(layer_vectors)
    details = {
        **provenance,
        "seed": args.seed,
        "count": args.permutations,
        "groups": groups.tolist(),
        "method": "independent label swap per pilot training group, shared across layers",
    }
    output = args.output if provenance["filter"] == "frequency" else args.output / provenance["filter"]
    save_npz(output / "permuted_cavs.npz", provenance=json.dumps(details),
             **vectors, group_flips=flips)


def match_background_alpha(alpha, eligible):
    """Match the skin alpha histogram exactly, placing heavier weights deeper in the background."""
    weights = np.sort(alpha[alpha > 0])
    positions = np.flatnonzero(eligible)
    if len(positions) < len(weights):
        return None
    # Padding lets depth decay at image borders as well as at excluded pixels.
    depth = distance_transform_edt(np.pad(eligible, 1))[1:-1, 1:-1].ravel()
    order = np.argsort(depth[positions], kind="stable")[-len(weights):]
    matched = np.zeros(alpha.size, dtype=alpha.dtype)
    matched[positions[order]] = weights
    return matched.reshape(alpha.shape)


def fit_background(args, rows, skin, mask_sizes, extraction, provenance):
    for path in (MODEL_PATH, CONFIG_PATH, Path("experiments/features/skin.py"),
                 Path("experiments/features/face_skin.py"), Path("experiments/occlusion/roi.py")):
        if digest(path) != extraction["files"][str(path)]:
            raise ValueError(f"Mask input differs from frozen extraction: {path}")
    samples = {sample.sample_id: sample for sample in load_manifest(MANIFEST, "pilot", require_generator=True)}
    config = load_config(CONFIG_PATH)
    segmenter = FaceSkinSegmenter()
    model = CNNDetection(weights_path=args.weights, device=args.device)
    captured = {}

    def capture(layer):
        def hook(_module, _inputs, output):
            captured[layer] = output.mean(dim=(-2, -1)).cpu().numpy()[0]
        return hook

    kept, audit = [], []
    edited = {layer: [] for layer in skin}
    method = provenance["filter"]
    filter_parameters = FILTER_PARAMETERS[method]["strong"]
    with ExitStack() as hooks, torch.inference_mode():
        for layer in skin:
            handle = getattr(model.model, layer).register_forward_hook(capture(layer))
            hooks.callback(handle.remove)
        for i, row in enumerate(rows):
            sample = samples[row["sample_id"]]
            if digest(sample.path) != extraction["images"][sample.sample_id]:
                raise ValueError(f"Pilot image differs from frozen extraction: {sample.sample_id}")
            rgb = load_rgb_image(sample.path)
            roi = compute_skin_roi(rgb, sample.sample_id, config)
            if roi.roi_failed:
                raise ValueError(f"Previously eligible pilot ROI failed: {sample.sample_id}")
            visible_skin = segmenter.visible_skin(rgb)
            metrics, forehead = measure_skin(rgb, roi, visible_skin)
            mask = (roi.masks["cheeks"] & visible_skin) | forehead
            alpha = np.clip((distance_transform_edt(mask) - 1) / 6, 0, 1)
            if (metrics["forehead_laplacian_variance"] is None or mask.sum() != mask_sizes[i]
                    or np.count_nonzero(alpha > .9) < 300):
                raise ValueError(f"Skin mask differs from frozen extraction: {sample.sample_id}")
            eligible = roi.masks["background"] & ~visible_skin & ~forehead_mask(roi.landmarks, mask.shape)
            background_alpha = match_background_alpha(alpha, eligible)
            audit_row = {
                "sample_id": sample.sample_id,
                "subset": row["subset"],
                "skin_alpha_pixels": int(np.count_nonzero(alpha)),
                "skin_alpha_sum": float(alpha.sum()),
                "eligible_background_pixels": int(eligible.sum()),
                "background_alpha_pixels": 0,
                "background_alpha_sum": 0.0,
                "changed_pixels": 0,
                "included": background_alpha is not None,
            }
            if background_alpha is not None:
                lum = rgb2gray(rgb).astype(np.float32)
                if method == "bilateral":
                    delta = cv2.bilateralFilter(lum, *filter_parameters) - lum
                else:
                    fine, coarse = filter_parameters
                    delta = gaussian_filter(lum, coarse) - gaussian_filter(lum, fine)
                rendered = np.clip(np.rint(rgb + (255 * background_alpha * delta)[..., None]),
                                   0, 255).astype(np.uint8)
                changed = np.any(rendered != rgb, axis=-1)
                if changed[~eligible].any():
                    raise ValueError(f"Background edit crossed the permitted ROI: {sample.sample_id}")
                audit_row.update(background_alpha_pixels=int(np.count_nonzero(background_alpha)),
                                 background_alpha_sum=float(background_alpha.sum()),
                                 changed_pixels=int(changed.sum()))
                model.forward_logits(model.preprocess_tensor(rendered))
                for layer in skin:
                    edited[layer].append(captured[layer])
                kept.append(i)
            audit.append(audit_row)
            if (i + 1) % 25 == 0 or i + 1 == len(rows):
                print(f"Background control {i + 1}/{len(rows)} pilot images ({len(kept)} matched)", flush=True)
    if not kept:
        raise ValueError("No pilot images have enough background for the matched control")

    vectors = {}
    indices = np.arange(len(kept))
    for layer in skin:
        matched_skin = skin[layer][kept]
        background = as_pairs(matched_skin[:, 0], np.stack(edited[layer]))
        for name, data in (("background", background), ("matched_skin", matched_skin)):
            cav, _, _, _ = fit(data, indices, l2=provenance["l2"], epochs=provenance["epochs"])
            vectors[f"{layer}_{name}"] = cav
    details = {
        **provenance,
        "matched_train_pairs": len(kept),
        "device": str(model.device),
        "method": f"{method} smoothing; shared images and alpha histogram; background excludes skin and forehead",
        "filter_parameters": filter_parameters,
    }
    output = args.output if method == "frequency" else args.output / method
    save_npz(output / "background_cavs.npz", provenance=json.dumps(details), **vectors)
    write_csv(output / "background_pilot_matches.csv", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=("permuted", "background"))
    parser.add_argument("--filter", choices=("frequency", "bilateral"), default="frequency",
                        help="Frequency scores all layers. Bilateral scores layer2.")
    parser.add_argument("--cav-dir", type=Path, default=CAV_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.permutations < 1 or args.threads < 1:
        parser.error("--permutations and --threads must be positive")
    torch.set_num_threads(args.threads)
    rows, skin, mask_sizes, extraction, provenance = control_inputs(args, method=args.filter)
    if args.control == "permuted":
        fit_null(args, rows, skin, provenance)
    else:
        fit_background(args, rows, skin, mask_sizes, extraction, provenance)


if __name__ == "__main__":
    main()
