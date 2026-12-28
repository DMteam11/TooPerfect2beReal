"""Measure paired CNNDetection responses to directional Cr attenuation."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from data.manifest import load_manifest, load_rgb_image
from models.cnndetection import CNNDetection


MANIFEST = Path("data/test_manifest.csv")
PILOT_MANIFEST = Path("data/pilot_manifest.csv")
WEIGHTS = Path("weights/blur_jpg_prob0.5.pth")
OUTPUT = Path("results/cr_frequency_ablation")
SUBSETS = {"stylegan": 1, "ffhq": 0}
IMAGE_SIZE = 256
MAX_ATTENUATION = 0.5
BOOTSTRAPS = 10_000
SEED = 20261227

# Full-range BT.601. A displacement along CR_TO_RGB leaves Y and Cb fixed.
LUMA = np.array([0.299, 0.587, 0.114])
RGB_TO_CR = (np.array([1.0, 0.0, 0.0]) - LUMA) / 1.402
CR_TO_RGB = np.array([1.402, -1.402 * LUMA[0] / LUMA[1], 0.0])
RGB_RMS_PER_CR_RMS = np.sqrt(np.mean(CR_TO_RGB**2))


def band_masks():
    axis = np.fft.fftfreq(IMAGE_SIZE)
    fx, fy = np.meshgrid(axis, axis)

    def positive_box(x, y):
        return (-1 / 16 <= x) & (x < 0) & (1 / 16 <= y) & (y < 1 / 8)

    target = positive_box(fx, fy) | positive_box(-fx, -fy)
    control = positive_box(-fy, fx) | positive_box(fy, -fx)
    if np.any(target & control) or not np.array_equal(
        np.sort((fx**2 + fy**2)[target]), np.sort((fx**2 + fy**2)[control])
    ):
        raise ValueError("Expected disjoint target and control masks with equal radii")
    return target, control


def rms(array):
    return float(np.sqrt(np.mean(array**2)))


def matched_edits(rgb, masks):
    """Scale both Cr edits to the weaker band after enforcing the RGB gamut."""
    spectrum = np.fft.fft2(rgb @ RGB_TO_CR, norm="ortho")
    components = [-np.fft.ifft2(spectrum * mask, norm="ortho").real for mask in masks]
    red, green = rgb[..., 0], rgb[..., 1]
    red_scale, green_scale = CR_TO_RGB[0], -CR_TO_RGB[1]
    lower = -np.minimum(red / red_scale, (1 - green) / green_scale)
    upper = np.minimum((1 - red) / red_scale, green / green_scale)
    max_rms = min(rms(np.clip(c * MAX_ATTENUATION, lower, upper)) for c in components)
    if max_rms == 0:
        raise ValueError("At least one frequency band has no removable Cr energy")

    edits, metrics = [], []
    for mask, component in zip(masks, components):
        low, high = 0.0, MAX_ATTENUATION
        for _ in range(20):
            scale = (low + high) / 2
            if rms(np.clip(scale * component, lower, upper)) < max_rms:
                low = scale
            else:
                high = scale
        raw_delta = high * component
        delta = np.clip(raw_delta, lower, upper)
        edited = np.clip(rgb + delta[..., None] * CR_TO_RGB, 0, 1)
        delta_spectrum = np.fft.fft2(delta, norm="ortho")
        band_power = np.sum(np.abs(spectrum[mask]) ** 2)
        remaining_power = np.sum(np.abs((spectrum + delta_spectrum)[mask]) ** 2)
        edits.append(edited)
        metrics.append({
            "rgb_rms": rms(delta) * RGB_RMS_PER_CR_RMS,
            "scale": high,
            "band_power_removed": float(1 - remaining_power / band_power),
            "gamut_limited_fraction": float(np.mean(raw_delta != delta)),
            "out_of_band_fraction": float(
                np.sum(np.abs(delta_spectrum[~mask]) ** 2) / np.sum(delta**2)
            ),
        })
    return edits, metrics


def test_samples(limit):
    def selected_rows(path):
        with path.open(newline="", encoding="utf-8-sig") as source:
            return [row for row in csv.DictReader(source) if row["subset"] in SUBSETS]

    pilot = selected_rows(PILOT_MANIFEST)
    test = selected_rows(MANIFEST)
    for field in ("sample_id", "identity_key", "phash"):
        if {r[field] for r in pilot} & {r[field] for r in test}:
            raise ValueError(f"Pilot and test share {field}")
    samples = {sample.sample_id: sample for sample in load_manifest(MANIFEST, "test")}
    for subset, label in SUBSETS.items():
        group = [samples[row["sample_id"]] for row in test if row["subset"] == subset]
        if not group or any(sample.label != label for sample in group):
            raise ValueError(f"Invalid test group: {subset}")
        yield from ((subset, sample) for sample in group[:limit])


@torch.inference_mode()
def score_test(model, samples, batch_size):
    masks = band_masks()
    rows = []
    images_per_batch = max(1, batch_size // 3)
    for start in range(0, len(samples), images_per_batch):
        tensors, batch_rows = [], []
        for subset, sample in samples[start:start + images_per_batch]:
            original = load_rgb_image(sample.path).astype(np.float64) / 255
            if original.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
                raise ValueError(f"Unexpected image shape: {sample.sample_id} {original.shape}")
            edits, metrics = matched_edits(original, masks)
            # Float32 input preserves the small chroma changes through preprocessing.
            tensors.extend(model.preprocess_tensor(image.astype(np.float32))
                           for image in (original, *edits))
            row = {"sample_id": sample.sample_id, "subset": subset, "label": sample.label}
            for variant, values in zip(("target", "control"), metrics):
                row.update({f"{variant}_{key}": value for key, value in values.items()})
            batch_rows.append(row)
        scores = model.forward_logits(torch.cat(tensors)).cpu().numpy().reshape(-1, 3)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite CNNDetection logit")
        for row, logits in zip(batch_rows, scores):
            original, target, control = map(float, logits)
            row.update(original_logit=original, target_logit=target, control_logit=control,
                       target_delta=target - original, control_delta=control - original,
                       target_minus_control=target - control)
        rows.extend(batch_rows)
        if len(rows) == len(samples) or len(rows) // 100 > start // 100:
            print(f"Scored {len(rows)}/{len(samples)} test images", flush=True)
    return rows


def summarize(rows):
    rng = np.random.default_rng(SEED)
    summaries, medians, bootstrap_medians = {}, {}, {}
    for subset in SUBSETS:
        group = [row for row in rows if row["subset"] == subset]
        target = np.array([r["target_delta"] for r in group])
        control = np.array([r["control_delta"] for r in group])
        paired = np.array([r["target_minus_control"] for r in group])
        median = float(np.median(paired))
        indices = rng.integers(len(group), size=(BOOTSTRAPS, len(group)))
        bootstrap = np.median(paired[indices], axis=1)
        summaries[subset] = {
            "n": len(group),
            "median_target_delta": float(np.median(target)),
            "median_control_delta": float(np.median(control)),
            "median_target_minus_control": median,
            "median_target_minus_control_ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "target_decreased_fraction": float(np.mean(target < 0)),
            "control_decreased_fraction": float(np.mean(control < 0)),
            "target_lower_than_control_fraction": float(np.mean(paired < 0)),
            **{f"median_{key}": float(np.median([r[key] for r in group]))
               for key in group[0] if key.startswith(("target_", "control_"))
               and key.endswith(("rms", "fraction", "removed"))},
            "max_rgb_rms_mismatch_255": 255 * max(
                abs(r["target_rgb_rms"] - r["control_rgb_rms"]) for r in group
            ),
        }
        medians[subset], bootstrap_medians[subset] = median, bootstrap
    return {"by_subset": summaries, "stylegan_minus_ffhq": {
        "difference_of_paired_medians": medians["stylegan"] - medians["ffhq"],
        "difference_of_paired_medians_ci95": np.quantile(
            bootstrap_medians["stylegan"] - bootstrap_medians["ffhq"], [0.025, 0.975]
        ).tolist(),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit-per-subset", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=18)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 3:
        parser.error("use at least one thread and a batch size of at least three")
    if args.limit_per_subset is not None:
        if args.limit_per_subset < 1 or args.output.resolve() == OUTPUT.resolve():
            parser.error("a limited run needs a positive sample limit and separate --output")
    torch.set_num_threads(args.threads)
    model = CNNDetection(weights_path=WEIGHTS, device=args.device)
    rows = score_test(model, list(test_samples(args.limit_per_subset)), args.batch_size)
    summary = summarize(rows)
    run_info = {
        "test_manifest_sha256": sha256(MANIFEST.read_bytes()).hexdigest(),
        "pilot_manifest_sha256": sha256(PILOT_MANIFEST.read_bytes()).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "weights_id": model.weights_id,
        "torch": str(torch.__version__),
        "device": args.device,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "limit_per_subset": args.limit_per_subset,
        "image_size": IMAGE_SIZE,
        "target_box_cycles_per_pixel": {"fx": [-1 / 16, 0], "fy": [1 / 16, 1 / 8]},
        "band_masks": "half-open target box and its conjugate, control rotated 90 degrees",
        "maximum_cr_amplitude_attenuation": MAX_ATTENUATION,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": SEED,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_image.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for filename, content in (("summary.json", summary), ("run_info.json", run_info)):
        (args.output / filename).write_text(json.dumps(content, indent=2) + "\n")


if __name__ == "__main__":
    main()
