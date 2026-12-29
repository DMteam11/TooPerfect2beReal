"""Pilot-only CAV checks for color uniformity and facial symmetry."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.color_symmetry_preview import color_edits, edit_regions, symmetry_edits
from experiments.features.face_geometry import MIRROR_INDEX, eye_centers
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.pose import SUBSETS, pose_from_landmarks
from experiments.features.skin import compute_skin_roi
from experiments.features.tcav_activations import digest, read_rows
from experiments.features.tcav_compare import assign_splits, write_csv
from experiments.features.tcav_test import save_npz
from experiments.occlusion.roi import detect_face, load_config

MANIFEST = Path("data/pilot_manifest.csv")
PREVIEW = Path("results/color_symmetry_preview/preview_metrics.csv")
OUTPUT = Path("results/color_symmetry_pilot")
SEED = 20261228
LIGHT, STRONG, SYMMETRY = 0.4, 0.8, 0.6
VARIANTS = ("original", "skin_light", "skin_strong", "background_light", "background_strong",
            "more_symmetric", "less_symmetric", "warp_control")


def edit_quality(geometry, landmarks, config, verify):
    """Measure rendered geometry on held-out images with the original eye axis fixed."""
    left, right = eye_centers(landmarks)
    center = (left + right) / 2
    distance = np.linalg.norm(right - left)
    horizontal = (right - left) / distance
    values = {}
    for variant in ("original", *VARIANTS[5:]):
        points = landmarks if variant == "original" else None
        if verify and variant != "original":
            points, _, _, _ = detect_face(geometry[variant], config)
        values[f"measured_{variant}_asymmetry"] = ""
        if points is not None:
            reflected = points - 2 * ((points - center) @ horizontal)[:, None] * horizontal
            values[f"measured_{variant}_asymmetry"] = float(
                np.linalg.norm(reflected[MIRROR_INDEX][17:] - points[17:], axis=1).mean() / distance
            )
    return values


def prepare(output, train_per_subset, heldout_per_subset):
    samples = {s.sample_id: s for s in load_manifest(MANIFEST, "pilot", require_generator=True)}
    audit = Path("data_prep/audit/140k_overlap_v2/decisions.csv")
    excluded = {row["sample_id"] for row in read_rows(audit) if row["primary_keep"] == "0"}
    if excluded & samples.keys():
        raise ValueError("Pilot includes a sample removed by the overlap audit")
    explored = {row["sample_id"] for row in read_rows(PREVIEW)}
    rng = np.random.default_rng(SEED)
    candidates = [dict(row, eligible=True) for row in read_rows(MANIFEST) if row["sample_id"] in samples]
    candidates = assign_splits(candidates, {}, rng)
    blocked_groups = {row["group"] for row in candidates if row["sample_id"] in explored}
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "edits"
    cache.mkdir(exist_ok=True)
    config = load_config()
    segmenter = FaceSkinSegmenter()
    accepted, rejected = [], []
    counts = Counter()
    quota = {"train": train_per_subset, "heldout": heldout_per_subset}

    for index in rng.permutation(len(candidates)):
        row = candidates[index]
        split, subset, sid = row["split"], row["subset"], row["sample_id"]
        if row["group"] in blocked_groups or counts[split, subset] == quota[split]:
            continue
        sample = samples[sid]
        rgb = load_rgb_image(sample.path)
        roi = compute_skin_roi(rgb, sid, config)
        try:
            if roi.roi_failed:
                raise ValueError(roi.failure_reason)
            pose = pose_from_landmarks(roi.landmarks)
            if not pose["pose_ok_15"]:
                raise ValueError("non_frontal")
            skin, background, face = edit_regions(rgb, roi, segmenter)
            light, light_metrics = color_edits(rgb, skin, background, LIGHT)
            strong, strong_metrics = color_edits(rgb, skin, background, STRONG)
            geometry, geometry_metrics = symmetry_edits(
                rgb, roi.landmarks, face, SYMMETRY, include_warp_control=True
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            rejected.append({"sample_id": sid, "split": split, "subset": subset, "reason": str(error)})
            continue
        quality = edit_quality(geometry, roi.landmarks, config, split == "heldout")
        edits = np.stack((rgb, light["skin_color"], strong["skin_color"], light["background_color"],
                          strong["background_color"], *(geometry[name] for name in VARIANTS[5:])))
        path = cache / f"{sid}.npz"
        save_npz(path, images=edits, variants=VARIANTS)
        accepted.append({"sample_id": sid, "split": split, "subset": subset, "group": row["group"],
                         "label": row["label"], "source_sha256": digest(sample.path),
                         "edits_sha256": digest(path), **pose, **geometry_metrics, **quality,
                         **{f"light_{key}": value for key, value in light_metrics.items()},
                         **{f"strong_{key}": value for key, value in strong_metrics.items()}})
        counts[split, subset] += 1
        if len(accepted) % 10 == 0:
            print(f"Prepared {len(accepted)} Pilot samples", flush=True)
        if all(counts[part, source] == target for part, target in quota.items() for source in SUBSETS):
            break

    if any(counts[part, source] != target for part, target in quota.items() for source in SUBSETS):
        raise ValueError(f"Insufficient eligible images for the requested Pilot quotas: {counts}")
    if {r["group"] for r in accepted if r["split"] == "train"} & {
        r["group"] for r in accepted if r["split"] == "heldout"
    }:
        raise ValueError("Pilot train and holdout share an image group")
    write_csv(output / "cohort.csv", sorted(accepted, key=lambda r: (r["split"], r["sample_id"])))
    if rejected:
        write_csv(output / "excluded_candidates.csv", rejected)
    (output / "cohort_info.json").write_text(json.dumps({
        "pilot_manifest_sha256": digest(MANIFEST), "seed": SEED, "train_per_subset": train_per_subset,
        "heldout_per_subset": heldout_per_subset, "excluded_preview_ids": sorted(explored),
        "excluded_preview_groups": sorted(blocked_groups), "color_strengths": [LIGHT, STRONG],
        "symmetry_strength": SYMMETRY, "variants": VARIANTS,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--train-per-subset", type=int, default=24)
    parser.add_argument("--heldout-per-subset", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare(args.output, args.train_per_subset, args.heldout_per_subset)


if __name__ == "__main__":
    main()
