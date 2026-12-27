"""Score the existing ten Pilot previews with the three project detectors."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data.manifest import load_rgb_image
from models.registry import create_model

ROOT = Path("results/color_symmetry_preview")
VARIANTS = ("original", "skin_color", "background_color", "more_symmetric", "less_symmetric")
MODELS = {
    "cnndetection": Path("weights/blur_jpg_prob0.5.pth"),
    "syntheticsight": Path("weights/syntheticsight.pth"),
    "univfd": Path("weights/univfd_fc_weights.pth"),
}


def main():
    torch.set_num_threads(2)
    with (ROOT / "preview_metrics.csv").open(newline="", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    if len(samples) != 10 or len({row["sample_id"] for row in samples}) != 10:
        raise ValueError("Expected exactly the ten distinct preview samples")
    with Path("data/pilot_manifest.csv").open(newline="", encoding="utf-8") as stream:
        pilot = {row["sample_id"]: row for row in csv.DictReader(stream)}
    if any(row["sample_id"] not in pilot or pilot[row["sample_id"]]["split"] != "pilot" for row in samples):
        raise ValueError("Preview includes an image outside the pilot manifest")

    rows = []
    provenance = {}
    for name, weights in MODELS.items():
        model = create_model(name, weights_path=weights, device="cpu")
        provenance[name] = {"weights_id": model.weights_id, "preprocessing": model.preprocessing}
        with (Path("results") / f"pilot_{name}" / "predictions.csv").open(newline="", encoding="utf-8") as stream:
            previous = {row["sample_id"]: float(row["score_fake"]) for row in csv.DictReader(stream)}
        for sample in samples:
            sample_id = sample["sample_id"]
            folder = ROOT / "samples" / sample_id
            reference = load_rgb_image(Path("data") / pilot[sample_id]["path"])
            original = load_rgb_image(folder / "original.png")
            if not np.array_equal(original, reference):
                raise ValueError(f"Preview original does not match Pilot: {sample_id}")
            scores, logits, hashes = {}, {}, {}
            for variant in VARIANTS:
                path = folder / f"{variant}.png"
                image = load_rgb_image(path)
                if image.shape != original.shape:
                    raise ValueError(f"Incorrect image dimensions: {path}")
                with torch.inference_mode():
                    logit = float(model.forward_logits(model.preprocess_tensor(image)).item())
                    score = float(torch.sigmoid(torch.tensor(logit)).item())
                if not np.isfinite(logit) or not 0 <= score <= 1:
                    raise ValueError(f"Invalid model output: {path}")
                scores[variant], logits[variant] = score, logit
                hashes[variant] = hashlib.sha256(path.read_bytes()).hexdigest()
            if abs(scores["original"] - previous[sample_id]) > 1e-5:
                raise ValueError(f"Original score differs from previous Pilot run: {name} {sample_id}")
            for variant in VARIANTS:
                rows.append({"sample_id": sample_id, "subset": sample["subset"], "model": name,
                             "variant": variant, "score_fake": scores[variant],
                             "delta_percentage_points": 100 * (scores[variant] - scores["original"]),
                             "fake_logit": logits[variant], "delta_logit": logits[variant] - logits["original"],
                             "image_sha256": hashes[variant]})
            print(name, sample_id, flush=True)
        del model

    output = ROOT / "pilot_scores.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "model_info.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
