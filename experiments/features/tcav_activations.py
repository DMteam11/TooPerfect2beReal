"""Extract paired CNNDetection activations for the skin-smoothing pilot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.color import rgb2gray

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter, MODEL_PATH
from experiments.features.skin import compute_skin_roi, measure_skin
from experiments.features.tcav_pilot import EXCLUSION_AUDIT, MANIFEST, WEIGHTS
from experiments.occlusion.roi import CONFIG_PATH, load_config
from models.cnndetection import CNNDetection


OUTPUT = Path("results/tcav_pilot_comparison")
LAYERS = {"layer3": 1024, "layer4": 2048}
FILTER_PARAMETERS = {
    "bilateral": {"light_medium": (13, .045, 3), "strong": (17, .09, 5)},
    "frequency": {"light_medium": (.5, 2.5), "strong": (.5, 3.5)},
}
AMOUNTS = {"light": .35, "medium": .65, "strong": 1.}


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(output, audit_path, layers=None):
    layers = LAYERS if layers is None else layers
    samples = load_manifest(MANIFEST, "pilot", require_generator=True)
    audit = read_rows(audit_path)
    if not audit or any(row["primary_keep"] not in {"0", "1"} for row in audit):
        raise ValueError("Invalid exclusion audit")
    excluded = [row for row in audit if row["primary_keep"] == "0"]
    excluded_ids = {row["sample_id"] for row in excluded}
    excluded_paths = {(MANIFEST.parent / row["path"]).resolve() for row in excluded}
    conflicts = [sample.sample_id for sample in samples
                 if sample.sample_id in excluded_ids or sample.path in excluded_paths]
    if conflicts:
        raise ValueError(f"Pilot includes excluded test samples: {conflicts}")

    cache = output / "activations"
    path = output / "extraction_inputs.json"
    files = (MANIFEST, WEIGHTS, MODEL_PATH, CONFIG_PATH,
             Path("experiments/features/tcav_activations.py"),
             Path("experiments/features/skin.py"),
             Path("experiments/features/face_skin.py"),
             Path("experiments/occlusion/roi.py"), Path("models/cnndetection.py"))
    stamp = json.loads(json.dumps({
        "files": {str(file): digest(file) for file in files},
        "audit_sha256": digest(audit_path),
        "excluded_ids_checked": len(excluded_ids),
        "images": {sample.sample_id: digest(sample.path) for sample in samples},
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "filters": FILTER_PARAMETERS,
        "blend": AMOUNTS,
        "feather_pixels": 6,
        "layers": layers,
    }))
    cache.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != stamp:
            raise ValueError("Activation cache inputs changed. Choose a fresh output directory.")
    elif any(cache.glob("*.npz")):
        raise ValueError("Missing cache provenance. Choose a fresh output directory.")
    else:
        path.write_text(json.dumps(stamp, indent=2) + "\n")

    torch.set_num_threads(2)
    model = CNNDetection(weights_path=WEIGHTS, device="cpu")
    segmenter = FaceSkinSegmenter()
    config = load_config(CONFIG_PATH)
    pending = {}
    hooks = []

    def capture(layer):
        def hook(_module, _inputs, tensor):
            pending[layer] = tensor.mean(dim=(-2, -1)).cpu().numpy()[0]
        return hook

    for layer in layers:
        module = getattr(model.model, layer)
        hooks.append(module.register_forward_hook(capture(layer)))

    def save_activation(image, variant, record):
        with torch.inference_mode():
            model.forward_logits(model.preprocess_tensor(image))
        for layer, size in layers.items():
            vector = pending[layer]
            if vector.shape != (size,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid {layer} activation")
            record[f"{layer}_{variant}"] = vector

    try:
        for index, sample in enumerate(samples, 1):
            target = cache / f"{sample.sample_id}.npz"
            if target.exists():
                continue
            rgb = load_rgb_image(sample.path)
            roi = compute_skin_roi(rgb, sample.sample_id, config)
            record = {}
            if roi.roi_failed:
                record["failure"] = roi.failure_reason
            else:
                skin = segmenter.visible_skin(rgb)
                metrics, forehead = measure_skin(rgb, roi, skin)
                mask = (roi.masks["cheeks"] & skin) | forehead
                alpha = np.clip((distance_transform_edt(mask) - 1) / 6, 0, 1)
                if metrics["forehead_laplacian_variance"] is None:
                    record["failure"] = "insufficient_forehead"
                elif np.count_nonzero(alpha > .9) < 300:
                    record["failure"] = "insufficient_skin"
                else:
                    record["mask_pixels"] = int(mask.sum())
                    save_activation(rgb, "original", record)
                    lum = rgb2gray(rgb).astype(np.float32)
                    for method, versions in FILTER_PARAMETERS.items():
                        deltas = {}
                        for version, params in versions.items():
                            if method == "bilateral":
                                deltas[version] = cv2.bilateralFilter(lum, *params) - lum
                            else:
                                fine, coarse = params
                                deltas[version] = gaussian_filter(lum, coarse) - gaussian_filter(lum, fine)
                        for level, amount in AMOUNTS.items():
                            version = "strong" if level == "strong" else "light_medium"
                            edited = np.clip(np.rint(rgb + (255 * amount * alpha * deltas[version])[..., None]),
                                             0, 255).astype(np.uint8)
                            if not np.array_equal(edited[~mask], rgb[~mask]):
                                raise ValueError(f"Edit outside the skin mask: {sample.sample_id}")
                            save_activation(edited, f"{method}_{level}", record)
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **record)
            temporary.replace(target)
            if index % 25 == 0 or index == len(samples):
                print(f"Processed {index}/{len(samples)} pilot images", flush=True)
    finally:
        for hook in hooks:
            hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=EXCLUSION_AUDIT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--layers", nargs="+", choices=("layer1", "layer2", "layer3", "layer4"),
                        default=list(LAYERS))
    args = parser.parse_args()
    dimensions = {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}
    extract(args.output, args.audit, {layer: dimensions[layer] for layer in args.layers})


if __name__ == "__main__":
    main()
