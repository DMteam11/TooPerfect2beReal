"""Generate color and symmetry previews without scoring the images.

Run from the project root: python -m experiments.features.color_symmetry_preview
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_dilation, distance_transform_edt, map_coordinates
from scipy.optimize import brentq
from skimage.color import lab2rgb, rgb2lab

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_geometry import MIRROR_INDEX, eye_centers
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.pose import SUBSETS, pose_from_landmarks
from experiments.features.skin import compute_skin_roi, forehead_mask
from experiments.occlusion.roi import load_config


def feather(mask: np.ndarray, width: float) -> np.ndarray:
    return np.clip((distance_transform_edt(mask) - 1) / width, 0, 1)


def match_background_area(eligible: np.ndarray, area: float) -> np.ndarray:
    depth = distance_transform_edt(np.pad(eligible, 1))[1:-1, 1:-1]

    def weights(cutoff):
        return np.clip((depth - cutoff) / 10, 0, 1)

    if weights(0).sum() < area:
        raise ValueError("too little eligible background for a matched area")
    cutoff = brentq(lambda value: weights(value).sum() - area, 0, depth.max())
    return weights(cutoff)


def chroma_delta(lab: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    chroma = lab[..., 1:]
    center = np.average(chroma[alpha > 0], axis=0, weights=alpha[alpha > 0])
    return alpha[..., None] * (center - chroma)


def apply_chroma(rgb: np.ndarray, lab: np.ndarray, delta: np.ndarray) -> np.ndarray:
    edited = rgb.copy()
    changed = np.any(delta != 0, axis=-1)
    if not changed.any():
        return edited
    pixels = lab[changed]
    step = delta[changed]
    target = pixels.copy()
    target[:, 1:] += step

    # Back off when clipping to sRGB would noticeably change lightness.
    for _ in range(5):
        converted = lab2rgb(target)
        bad_lightness = np.abs(rgb2lab(converted)[:, 0] - pixels[:, 0]) > 0.1
        if not bad_lightness.any():
            break
        step[bad_lightness] *= 0.5
        target[bad_lightness, 1:] = pixels[bad_lightness, 1:] + step[bad_lightness]
    else:
        target[bad_lightness] = pixels[bad_lightness]
        converted = lab2rgb(target)

    edited[changed] = np.rint(255 * converted).astype(np.uint8)
    return edited


def color_edits(rgb, skin_area, background_area, strength):
    skin = feather(skin_area, 4)
    if np.count_nonzero(skin) < 100:
        raise ValueError("too little visible skin")
    background = match_background_area(background_area, skin.sum())

    lab = rgb2lab(rgb)
    masks = (skin, background)
    deltas = [chroma_delta(lab, mask) for mask in masks]
    magnitudes = [np.linalg.norm(delta[mask > 0], axis=1).sum() / mask.sum()
                  for delta, mask in zip(deltas, masks)]
    common_magnitude = strength * min(magnitudes)
    if common_magnitude < 0.2:
        raise ValueError("too little chroma variation for a visible paired edit")

    scales = [common_magnitude / magnitude for magnitude in magnitudes]

    def render(index):
        mask, delta = masks[index], deltas[index]
        edited = apply_chroma(rgb, lab, delta * scales[index])
        active = mask > 0
        change = rgb2lab(edited)[active] - lab[active]
        chroma_change = np.linalg.norm(change[:, 1:], axis=1).sum() / mask.sum()
        return edited, chroma_change, np.abs(change[:, 0]).mean()

    rendered = [render(0), render(1)]
    # Gamut limits and rounding change the realized dose after converting to RGB.
    for _ in range(2):
        stronger = int(rendered[1][1] > rendered[0][1])
        larger = rendered[stronger][1]
        smaller = rendered[1 - stronger][1]
        if larger - smaller <= 0.1:
            break
        scales[stronger] *= smaller / larger
        rendered[stronger] = render(stronger)

    colors, metrics = {}, {}
    for name, mask, (edited, chroma_change, avg_lightness) in zip(("skin", "background"), masks, rendered):
        if np.array_equal(edited, rgb):
            raise ValueError(f"{name} edit is unchanged after quantization")
        colors[f"{name}_color"] = edited
        metrics[f"{name}_pixels"] = int(np.count_nonzero(mask))
        metrics[f"{name}_effective_pixels"] = float(mask.sum())
        metrics[f"{name}_chroma_change_per_effective_pixel"] = float(chroma_change)
        metrics[f"{name}_mean_abs_lightness_change"] = float(avg_lightness)
    colors["edit_areas"] = region_overlay(rgb, skin, background)
    return colors, metrics


def region_overlay(rgb: np.ndarray, skin: np.ndarray, background: np.ndarray) -> np.ndarray:
    overlay = rgb.astype(float)
    for alpha, color in ((skin, (250, 184, 64)), (background, (47, 179, 248))):
        opacity = 0.55 * alpha[..., None]
        overlay = (1 - opacity) * overlay + opacity * np.array(color)
    return np.rint(overlay).astype(np.uint8)


def symmetry_edits(rgb, landmarks, face_area, strength, *, include_warp_control=False):
    eyes = np.stack(eye_centers(landmarks))
    center = eyes.mean(axis=0)
    eye_distance = np.linalg.norm(eyes[1] - eyes[0])
    horizontal = (eyes[1] - eyes[0]) / eye_distance

    def reflect(points):
        return points - 2 * ((points - center) @ horizontal)[:, None] * horizontal

    # Keep the jaw as fixed anchors. Pair the remaining features across the eye midline.
    residual = reflect(landmarks[MIRROR_INDEX]) - landmarks
    shift = residual / 2
    shift[:17] = 0
    max_shift = np.linalg.norm(shift, axis=1).max()
    if max_shift < 0.3:
        raise ValueError("too little landmark asymmetry for a visible geometry edit")
    shift *= min(strength, 0.07 * eye_distance / max_shift)
    depth = distance_transform_edt(face_area)
    alpha = np.clip((depth - 1) / 6, 0, 1)
    y, x = np.nonzero(alpha > 0)
    if x.size == 0:
        raise ValueError("no editable face interior")
    grid = np.column_stack((x, y))
    # Fixed points on the facial boundary limit the warp around hair and background.
    edge_y, edge_x = np.nonzero(face_area & (depth < 2))
    edge = np.column_stack((edge_x, edge_y))
    edge = edge[::max(1, len(edge) // 32)]
    geometry, metrics = {}, {}
    moves = {"more_symmetric": shift, "less_symmetric": -shift}
    if include_warp_control:
        # Rotating the antisymmetric move by 90 degrees preserves its per-point length
        # but makes the displacement itself mirror-symmetric around the original axis.
        moves["warp_control"] = np.column_stack((-shift[:, 1], shift[:, 0]))
    for name, move in moves.items():
        target = landmarks + move
        controls = np.concatenate((target, edge))
        displacement = np.concatenate((landmarks - target, np.zeros_like(edge)))
        inverse = RBFInterpolator(controls, displacement, smoothing=1e-4)
        source_x, source_y = (grid + inverse(grid) * alpha[y, x, None]).T
        edited = rgb.copy()
        for channel in range(3):
            edited[y, x, channel] = map_coordinates(
                rgb[..., channel], (source_y, source_x), order=1, mode="nearest"
            )
        if np.array_equal(edited, rgb):
            raise ValueError(f"{name} edit is unchanged after quantization")
        geometry[name] = edited
        metrics[f"{name}_target_asymmetry"] = float(
            np.linalg.norm(reflect(target[MIRROR_INDEX])[17:] - target[17:], axis=1).mean() / eye_distance
        )
    geometry["landmark_moves"] = landmark_overlay(rgb, landmarks, shift)
    metrics["original_asymmetry"] = float(np.linalg.norm(residual[17:], axis=1).mean() / eye_distance)
    metrics["max_displacement_px"] = float(np.linalg.norm(shift, axis=1).max())
    return geometry, metrics


def edit_regions(rgb, roi, segmenter):
    visible_skin = segmenter.visible_skin(rgb)
    forehead = forehead_mask(roi.landmarks, rgb.shape[:2])
    skin = (roi.masks["cheeks"] | forehead) & visible_skin
    background = roi.masks["background"] & ~binary_dilation(forehead | visible_skin, iterations=5)
    face = ~roi.masks["background"] | (forehead & visible_skin)
    return skin, background, face


def landmark_overlay(rgb, landmarks, shift):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for point, move in zip(landmarks[17:], shift[17:]):
        draw.line((tuple(point - 3 * move), tuple(point + 3 * move)), fill="white", width=1)
        for end, color in ((point + 3 * move, "#56e6a4"), (point - 3 * move, "#ff9b71")):
            x, y = end
            draw.ellipse((x - 1.2, y - 1.2, x + 1.2, y + 1.2), fill=color)
    return np.asarray(image)


def write_sheet(path, rows, variants):
    tile, gap, top, footer = 256, 12, 42, 24
    width = gap + (tile + gap) * len(variants)
    height = top + (tile + footer + gap) * len(rows)
    canvas = Image.new("RGB", (width, height), "#f3f4f6")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=17)
    caption = ImageFont.load_default(size=14)
    for col, (_, label) in enumerate(variants):
        draw.text((gap + col * (tile + gap), 14), label, fill="#152033", font=heading)
    for row, (sample_id, images) in enumerate(rows):
        y = top + row * (tile + footer + gap)
        for col, (key, _) in enumerate(variants):
            image = Image.fromarray(images[key])
            image.thumbnail((tile, tile), Image.Resampling.LANCZOS)
            x = gap + col * (tile + gap)
            canvas.paste(image, (x + (tile - image.width) // 2, y + (tile - image.height) // 2))
        draw.text((gap, y + tile + 4), sample_id, fill="#344359", font=caption)
    canvas.save(path)


def generate(args):
    manifest = Path("data/pilot_manifest.csv")
    samples = load_manifest(manifest, "pilot")
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        subsets = {row["sample_id"]: row["subset"] for row in csv.DictReader(stream)}
    rng = np.random.default_rng(args.seed)
    config = load_config()
    segmenter = FaceSkinSegmenter()
    pages = [[] for _ in range(args.per_subset)]
    results = []
    for subset in SUBSETS:
        candidates = [sample for sample in samples if subsets[sample.sample_id] == subset]
        selected = 0
        for index in rng.permutation(len(candidates)):
            sample = candidates[index]
            rgb = load_rgb_image(sample.path)
            roi = compute_skin_roi(rgb, sample.sample_id, config)
            if roi.roi_failed:
                continue
            pose = pose_from_landmarks(roi.landmarks)
            if not pose["pose_ok_15"]:
                continue
            skin, background, face = edit_regions(rgb, roi, segmenter)
            try:
                colors, color_metrics = color_edits(rgb, skin, background, args.color_strength)
                geometry, geometry_metrics = symmetry_edits(rgb, roi.landmarks, face, args.symmetry_strength)
            except (ValueError, np.linalg.LinAlgError) as error:
                print(f"Skipping {sample.sample_id}: {error}", flush=True)
                continue

            images = {"original": rgb, **colors, **geometry}
            folder = args.out / "samples" / sample.sample_id
            folder.mkdir(parents=True, exist_ok=True)
            for name, image in images.items():
                Image.fromarray(image).save(folder / f"{name}.png")
            pages[selected].append((sample.sample_id, images))
            selected += 1
            results.append({"sample_id": sample.sample_id, "subset": subset, "seed": args.seed,
                            "color_strength": args.color_strength, "symmetry_strength": args.symmetry_strength, **pose,
                            **color_metrics, **geometry_metrics})
            print(f"Prepared {sample.sample_id}", flush=True)
            if selected == args.per_subset:
                break
        if selected != args.per_subset:
            raise RuntimeError(f"Only {selected} suitable Pilot images for {subset}")

    with (args.out / "preview_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for index, page in enumerate(pages, start=1):
        write_sheet(args.out / f"color_{index}.png", page, (
            ("original", "Original"), ("skin_color", "Skin only"),
            ("background_color", "Background only"), ("edit_areas", "Skin (gold) / background (blue)"),
        ))
        write_sheet(args.out / f"symmetry_{index}.png", page, (
            ("original", "Original"), ("more_symmetric", "More symmetric"),
            ("less_symmetric", "Less symmetric"), ("landmark_moves", "Green: more / orange: less (x3)"),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/color_symmetry_preview"))
    parser.add_argument("--per-subset", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--color-strength", type=float, default=0.8)
    parser.add_argument("--symmetry-strength", type=float, default=0.6)
    args = parser.parse_args()
    if args.per_subset < 1:
        parser.error("--per-subset must be positive")
    if not all(0 < value <= 1 for value in (args.color_strength, args.symmetry_strength)):
        parser.error("strengths must be greater than 0 and at most 1")
    generate(args)


if __name__ == "__main__":
    main()
