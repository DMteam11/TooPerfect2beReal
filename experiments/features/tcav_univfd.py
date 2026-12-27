"""Compare patch and CLS smoothness TCAVs in UnivFD's intermediate CLIP blocks."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import minimize
from scipy.special import expit
from skimage.color import rgb2gray
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter, MODEL_PATH
from experiments.features.skin import compute_skin_roi, forehead_mask, measure_skin
from experiments.features.tcav_activations import AMOUNTS, FILTER_PARAMETERS, digest, read_rows
from experiments.features.tcav_compare import bootstrap_indices, write_csv
from experiments.features.tcav_test import CAV_DIR, MANIFEST, WEIGHTS as CNN_WEIGHTS
from experiments.features.tcav_test import frozen_inputs, save_npz, test_inputs
from experiments.features.tcav_test_controls import SEED, match_background_alpha
from experiments.features.tcav_test_report import METRICS, groups, holm_adjust, permutation_tests, summarize
from experiments.occlusion.roi import CONFIG_PATH, load_config
from models.univfd import UnivFDDetector

OUTPUT = Path("results/tcav_univfd")
WEIGHTS = Path("weights/univfd_fc_weights.pth")
FORMAL_SCORES = Path("docs/validation/formal_results/univfd/predictions.csv")
PILOT_MANIFEST = Path("data/pilot_manifest.csv")
PILOT_MATCHES = Path("results/tcav_test/background_pilot_matches.csv")
BLOCKS = (11, 17)
TOKENS = ("patch", "cls")
REGIONS = ("skin", "background", "global")
PATCH_GRID = 16
PATCH_COUNT = PATCH_GRID ** 2
PATCH_SIZE = 14
CROP_SIZE = PATCH_GRID * PATCH_SIZE
GRADIENT_CHUNK = 64
PILOT_CHUNK = 24
LEVELS = ("light", "medium", "strong")
CONDITIONS = ("original", *(f"{region}_{level}" for level in LEVELS for region in REGIONS))
CAV_KEYS = tuple((token, region) for token in TOKENS for region in REGIONS)
BOOTSTRAPS = 30
PERMUTATIONS = 999
RANDOM_DIRECTIONS = 199
BOOTSTRAP_SEED = 20261210
RANDOM_SEED = 20261206


def center_crop(array):
    start = (256 - CROP_SIZE) // 2
    return array[start:start + CROP_SIZE, start:start + CROP_SIZE]


def region_weights(rgb, sample_id, segmenter, config):
    roi = compute_skin_roi(rgb, sample_id, config)
    if roi.roi_failed:
        return None, roi.failure_reason
    visible = segmenter.visible_skin(rgb)
    metrics, forehead = measure_skin(rgb, roi, visible)
    skin_mask = (roi.masks["cheeks"] & visible) | forehead
    skin = np.clip((distance_transform_edt(skin_mask) - 1) / 6, 0, 1)
    if metrics["forehead_laplacian_variance"] is None or np.count_nonzero(skin > .9) < 300:
        return None, "insufficient_skin_or_forehead"
    allowed_background = roi.masks["background"] & ~visible & ~forehead_mask(roi.landmarks, skin.shape)
    background = match_background_alpha(skin, allowed_background)
    if background is None:
        return None, "insufficient_background"
    return np.stack((skin, background)), "ok"


def render_edits(rgb, local_weights, levels):
    luminance = rgb2gray(rgb).astype(np.float32)
    weights = (*local_weights, np.ones(rgb.shape[:2], dtype=local_weights.dtype))
    edits = {"original": rgb}
    for level in levels:
        strength = "strong" if level == "strong" else "light_medium"
        fine, coarse = FILTER_PARAMETERS["frequency"][strength]
        delta = gaussian_filter(luminance, coarse) - gaussian_filter(luminance, fine)
        for region, alpha in zip(REGIONS, weights):
            # Match the multiplication and rounding in the existing CNNDetection edits.
            rendered = np.clip(np.rint(rgb + (255 * AMOUNTS[level] * alpha * delta)[..., None]),
                               0, 255).astype(np.uint8)
            edits[f"{region}_{level}"] = rendered
    return edits


def pilot_inputs():
    index = frozen_inputs(CAV_DIR)
    extraction = json.loads((CAV_DIR / "extraction_inputs.json").read_text())
    for path in (PILOT_MANIFEST, MODEL_PATH, CONFIG_PATH, Path("experiments/features/skin.py"),
                 Path("experiments/features/face_skin.py"), Path("experiments/occlusion/roi.py")):
        if digest(path) != extraction["files"][str(path)]:
            raise ValueError(f"Pilot input differs from the frozen extraction: {path}")
    matched = {row["sample_id"] for row in read_rows(PILOT_MATCHES) if row["included"] == "True"}
    rows = read_rows(CAV_DIR / "split.csv")
    training = [r for r in rows if r["train_mixed"] == "True" and r["sample_id"] in matched]
    holdout = [r for r in rows if r["split"] == "heldout" and r["eligible"] == "True"]
    if not training or not holdout or {r["sample_id"] for r in training} != matched:
        raise ValueError("Invalid matched pilot membership")
    if {r["group"] for r in training} & {r["group"] for r in holdout}:
        raise ValueError("Pilot splits share a group")
    samples = {s.sample_id: s for s in load_manifest(PILOT_MANIFEST, "pilot", require_generator=True)}
    return index, extraction, samples, training, holdout


def mask_chunks(args, generate=False):
    _, extraction, samples, training, holdout = pilot_inputs()
    chosen = training + holdout
    directory = args.output / "masks"
    directory.mkdir(parents=True, exist_ok=True)
    if generate:
        segmenter = FaceSkinSegmenter()
        config = load_config(CONFIG_PATH)
        reference = {r["sample_id"]: r for r in read_rows(PILOT_MATCHES) if r["included"] == "True"}
    for start in range(0, len(chosen), PILOT_CHUNK):
        rows = chosen[start:start + PILOT_CHUNK]
        ids = [row["sample_id"] for row in rows]
        path = directory / f"{start:04}.npz"
        stamp = {"version": 1, "activation_inputs_sha256": digest(CAV_DIR / "extraction_inputs.json"),
                 "images": [extraction["images"][sid] for sid in ids]}
        if generate and not path.exists():
            masks, statuses = [], []
            for sid, expected in zip(ids, stamp["images"]):
                sample = samples[sid]
                if digest(sample.path) != expected:
                    raise ValueError(f"Pilot image differs from the frozen extraction: {sid}")
                rgb = load_rgb_image(sample.path)
                if rgb.shape != (256, 256, 3):
                    raise ValueError(f"Expected a 256x256 RGB pilot image for {sid}")
                weights, status = region_weights(rgb, sid, segmenter, config)
                if sid in reference:
                    target = reference[sid]
                    sizes = [int(target[f"{region}_alpha_pixels"]) for region in REGIONS[:2]]
                    sums = [float(target[f"{region}_alpha_sum"]) for region in REGIONS[:2]]
                    if (weights is None or not np.array_equal(np.count_nonzero(weights, axis=(1, 2)), sizes)
                            or not np.allclose(weights.sum(axis=(1, 2)), sums, rtol=0, atol=1e-7)):
                        raise ValueError(f"Rebuilt pilot mask disagrees with the existing match: {sid}")
                if status == "ok":
                    edits = render_edits(rgb, weights, ("strong",))
                    if not all(np.any(center_crop(edits[f"{r}_strong"]) != center_crop(rgb)) for r in REGIONS):
                        status = "no_edit_after_crop"
                masks.append(weights if weights is not None else np.zeros((2, 256, 256)))
                statuses.append(status)
            save_npz(path, sample_ids=ids, weights=np.stack(masks), statuses=statuses,
                     provenance=json.dumps(stamp))
            print(f"UnivFD pilot masks: {start + len(rows)}/{len(chosen)}", flush=True)
        with np.load(path, allow_pickle=False) as archive:
            if archive["sample_ids"].tolist() != ids or json.loads(str(archive["provenance"])) != stamp:
                raise ValueError(f"Pilot mask cache provenance mismatch: {path}")
            yield rows, archive["weights"], archive["statuses"].tolist()


def prepare_masks(args):
    for _ in mask_chunks(args, generate=True):
        pass


def pilot_batches(args, samples, split):
    for rows, masks, statuses in mask_chunks(args):
        yield [(row, load_rgb_image(samples[row["sample_id"]].path), alpha)
               for row, alpha, status in zip(rows, masks, statuses)
               if row["split"] == split and status == "ok"]


def embed_edits(model, images, batch_size):
    """Return fake logits and the two feature representations at both blocks."""
    with capture_blocks(model, BLOCKS) as captured, torch.inference_mode():
        for start in range(0, len(images), batch_size):
            inputs = torch.cat([model.preprocess_tensor(image) for image in images[start:start + batch_size]])
            logits = model.forward_logits(inputs)
            pooled = torch.stack([pooled_features(captured[b]) for b in BLOCKS], dim=1)
            patches = torch.stack([captured[b][1:].permute(1, 0, 2) for b in BLOCKS], dim=1)
            yield logits.cpu().numpy(), pooled.cpu().numpy(), patches.cpu().numpy()
            captured.clear()


def fit_direction(pairs, l2, *, max_iterations=200):
    """Solve the existing standardized, L2-regularized LR objective to convergence."""
    raw = np.concatenate((pairs[:, 0], pairs[:, 1])).astype(np.float64)
    center, scale = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-4)
    features = (raw - center) / scale
    labels = np.repeat((0., 1.), len(pairs))

    def objective(parameters):
        weights, intercept = parameters[:-1], parameters[-1]
        logits = features @ weights + intercept
        loss = np.mean(np.logaddexp(0., logits) - labels * logits) + .5 * l2 * (weights @ weights)
        residuals = (expit(logits) - labels) / len(labels)
        gradient = features.T @ residuals + l2 * weights
        return loss, np.append(gradient, residuals.sum())

    solution = minimize(objective, np.zeros(features.shape[1] + 1), jac=True, method="L-BFGS-B",
                        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": max_iterations})
    if not solution.success:
        raise ValueError(f"CAV optimization failed: {solution.message}")
    weights = solution.x[:-1] / scale
    length = np.linalg.norm(weights)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("The concept direction has zero or non-finite length")
    return weights / length, weights, float(solution.x[-1] - weights @ center)


def fit_pilot(args, model, index, samples):
    cache = args.output / "training_features.npz"
    rows = [row for records, _, statuses in mask_chunks(args) for row, status in zip(records, statuses)
            if row["split"] == "train" and status == "ok"]
    ids = [row["sample_id"] for row in rows]
    cache_data = {"version": 1, "weights_id": model.weights_id, "sample_ids": ids,
                  "blocks": list(BLOCKS), "tokens": list(TOKENS), "regions": list(REGIONS),
                  "masks": [digest(path) for path in sorted((args.output / "masks").glob("*.npz"))]}
    if not rows:
        raise ValueError("No valid pilot training pairs")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            if json.loads(str(archive["provenance"])) != cache_data:
                raise ValueError("Pilot activation inputs changed. Use a fresh output directory.")
            data = archive["data"]
    else:
        variants = ("original", *(f"{region}_strong" for region in REGIONS))
        pooled = []
        for batch in pilot_batches(args, samples, "train"):
            images = [image for _, rgb, alpha in batch for image in render_edits(rgb, alpha, ("strong",)).values()]
            pooled.extend(features for _, features, _ in embed_edits(model, images, args.batch_size))
            if batch:
                print(f"UnivFD training features: {sum(len(a) for a in pooled) // len(variants)}/{len(rows)}", flush=True)
        data = np.concatenate(pooled).reshape(len(rows), len(variants), len(BLOCKS), len(TOKENS), -1)
        save_npz(cache, data=data, provenance=json.dumps(cache_data))
    fits = {}
    for bi, block in enumerate(BLOCKS):
        for ti, token in enumerate(TOKENS):
            for ri, region in enumerate(REGIONS, start=1):
                features = data[:, [0, ri], bi, ti]
                vector, raw, intercept = fit_direction(features, index["l2"])
                if (features[:, 1] - features[:, 0]).mean(axis=0) @ vector <= 0:
                    raise ValueError(f"CAV orientation disagrees with training edits: {block}/{token}/{region}")
                fits[block, token, region] = (vector, raw, intercept, features)
    return rows, fits


def patch_coverage(alpha):
    return center_crop(alpha).reshape(PATCH_GRID, PATCH_SIZE, PATCH_GRID, PATCH_SIZE).mean(axis=(1, 3)).ravel()


def evaluate_pilot(args, model, samples, fits):
    rows, activations, logits, maps, coverages = [], [], [], [], []
    patch_vectors = np.stack([[fits[block, "patch", region][0] for region in REGIONS] for block in BLOCKS])
    batches = pilot_batches(args, samples, "heldout")
    for batch in batches:
        if not batch:
            continue
        images = [image for _, rgb, alpha in batch for image in render_edits(rgb, alpha, LEVELS).values()]
        scores, pooled, projected = [], [], []
        for values, features, patches in embed_edits(model, images, args.batch_size):
            scores.extend(values)
            pooled.extend(features)
            projected.extend(np.einsum("nbpd,brd->nbrp", patches, patch_vectors, optimize=True))
        scores = np.array(scores).reshape(len(batch), len(CONDITIONS))
        features = np.array(pooled).reshape(len(batch), len(CONDITIONS), len(BLOCKS), len(TOKENS), -1)
        projections = np.array(projected).reshape(len(batch), len(CONDITIONS), len(BLOCKS), len(REGIONS), PATCH_COUNT)
        maps.extend(np.stack([projections[:, CONDITIONS.index(f"{region}_strong"), :, ri]
                              - projections[:, 0, :, ri] for ri, region in enumerate(REGIONS)], axis=2))
        coverages.extend([np.stack([*(patch_coverage(a) for a in alpha), np.ones(PATCH_COUNT)]) for _, _, alpha in batch])
        rows.extend(row for row, _, _ in batch)
        logits.extend(scores)
        activations.extend(features)
        print(f"UnivFD held-out features: {len(rows)}", flush=True)
    if not rows:
        raise ValueError("No valid held-out pilot pairs")
    return rows, np.array(activations), np.array(logits), np.array(maps), np.array(coverages)


def validate_cavs(args, rows, fits, activations):
    summary, per_image = [], []
    for bi, block in enumerate(BLOCKS):
        for ti, token in enumerate(TOKENS):
            for region in REGIONS:
                vector, raw, intercept, _ = fits[block, token, region]
                indices = [0, *(CONDITIONS.index(f"{region}_{level}") for level in LEVELS)]
                features = activations[:, indices, bi, ti]
                scores = features @ vector
                paired = scores[:, -1] > scores[:, 0]
                monotonic = (np.diff(scores, axis=1) > 0).all(axis=1)
                predictions = features[:, [0, -1]] @ raw + intercept > 0
                accuracy = .5 * ((~predictions[:, 0]).mean() + predictions[:, 1].mean())
                prefix = {"block": block, "token": token, "region": region}
                summary.append({**prefix, "n": len(rows), "accuracy": accuracy,
                                "positive_pairs": int(paired.sum()), "increasing": int(monotonic.sum()),
                                "median_strong_delta": np.median(scores[:, -1] - scores[:, 0])})
                per_image.extend({**prefix, "sample_id": row["sample_id"], "subset": row["subset"],
                                  **dict(zip(("original", *LEVELS), projection))}
                                 for row, projection in zip(rows, scores))
    write_csv(args.output / "pilot_cavs.csv", summary)
    write_csv(args.output / "pilot_projections.csv", per_image)
    # Select one shared block using holdout concept ordering, without using formal logits or gradients.
    selection = {block: [r for r in summary if r["block"] == block] for block in BLOCKS}
    return max(BLOCKS, key=lambda b: (sum(r["increasing"] for r in selection[b]),
                                     sum(r["positive_pairs"] for r in selection[b]), -b))


def run_pilot(args, model):
    index, _, samples, _, _ = pilot_inputs()
    train, fits = fit_pilot(args, model, index, samples)
    heldout, features, logits, maps, coverage = evaluate_pilot(args, model, samples, fits)
    block = validate_cavs(args, heldout, fits, features)
    chosen = BLOCKS.index(block)
    vectors, paired_features = [], []
    for token, region in CAV_KEYS:
        vector, _, _, pairs = fits[block, token, region]
        vectors.append(vector)
        paired_features.append(pairs)
    statuses = Counter(status for _, _, records in mask_chunks(args) for status in records)
    stamp = {"block": block, "weights_id": model.weights_id, "fit": {"l2": index["l2"], "solver": "L-BFGS-B"},
             "pilot_manifest_sha256": digest(PILOT_MANIFEST), "split_sha256": index["split_sha256"],
             "candidate_blocks": list(BLOCKS), "masks": dict(statuses),
             "training_features_sha256": digest(args.output / "training_features.npz")}
    save_npz(args.output / "pilot.npz", provenance=json.dumps(stamp),
             train_ids=[row["sample_id"] for row in train], train_groups=[row["group"] for row in train],
             heldout_ids=[row["sample_id"] for row in heldout], vectors=np.stack(vectors),
             paired_features=np.stack(paired_features), logits=logits, maps=maps[:, chosen], coverage=coverage)
    print(f"UnivFD pilot frozen: block {block}, {len(train)} train pairs and {len(heldout)} held-out pairs", flush=True)


def fit_controls(args):
    cache = args.output / "controls"
    cache.mkdir(exist_ok=True)
    artifact = args.output / "pilot.npz"
    with np.load(artifact, allow_pickle=False) as archive:
        data, group_names = archive["paired_features"], archive["train_groups"]
        l2 = json.loads(str(archive["provenance"]))["fit"]["l2"]
    indices = np.arange(len(group_names))
    draws = bootstrap_indices([{"group": name} for name in group_names], indices,
                              np.random.default_rng(BOOTSTRAP_SEED), count=BOOTSTRAPS)
    names, inverse = np.unique(group_names, return_inverse=True)
    flips = np.random.default_rng(SEED).integers(2, size=(PERMUTATIONS, len(names)), dtype=np.int8)
    swapped = flips[:, inverse].astype(bool)
    stamp = {"pilot_sha256": digest(artifact), "bootstrap_seed": BOOTSTRAP_SEED, "permutation_seed": SEED,
             "bootstrap_count": BOOTSTRAPS, "permutation_count": PERMUTATIONS}
    for pairs, (token, region) in zip(data, CAV_KEYS):
        path = cache / f"{token}_{region}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                if json.loads(str(archive["provenance"])) != stamp:
                    raise ValueError(f"Controls were fit against different pilot inputs: {path}")
            continue
        bootstrap = [fit_direction(pairs[draw], l2)[0] for draw in draws]
        null = []
        for mask in swapped:
            permuted = pairs.copy()
            permuted[mask] = permuted[mask][:, ::-1]
            null.append(fit_direction(permuted, l2)[0])
            if len(null) % 250 == 0:
                print(f"UnivFD permutations {token}/{region}: {len(null)}/{PERMUTATIONS}", flush=True)
        save_npz(path, bootstrap=np.stack(bootstrap), permuted=np.stack(null), provenance=json.dumps(stamp))
        print(f"UnivFD controls complete: {token}/{region}", flush=True)


def heldout_summaries(args, rows, logits, maps, coverage):
    spatial = []
    for row, deltas, masks in zip(rows, maps, coverage):
        for region, delta, footprint in zip(REGIONS[:2], deltas, masks):
            inside, outside = footprint >= .2, footprint == 0
            if inside.any() and outside.any():
                inside_mean, outside_mean = np.abs(delta[inside]).mean(), np.abs(delta[outside]).mean()
                spatial.append({"sample_id": row["sample_id"], "subset": row["subset"], "region": region,
                                "inside_patches": int(inside.sum()), "outside_patches": int(outside.sum()),
                                "mean_abs_inside": inside_mean, "mean_abs_outside": outside_mean,
                                "inside_outside_ratio": inside_mean / outside_mean if outside_mean > 0 else ""})
    write_csv(args.output / "spatial_projection.csv", spatial)
    pairs = []
    for row, scores, masks in zip(rows, logits, coverage):
        for index, condition in enumerate(CONDITIONS[1:], start=1):
            region, _ = condition.split("_")
            pairs.append({"sample_id": row["sample_id"], "subset": row["subset"], "condition": condition,
                          "cropped_alpha_pixels_equivalent": masks[REGIONS.index(region)].sum() * PATCH_SIZE ** 2,
                          "original_logit": float(scores[0]), "edited_logit": float(scores[index]),
                          "delta_logit": float(scores[index] - scores[0])})
    write_csv(args.output / "pilot_edited_scores.csv", pairs)


def overlay(rgb, scores, limit, footprint=None):
    z = np.clip(scores.reshape(PATCH_GRID, PATCH_GRID) / limit, -1, 1)
    heat = np.where(z[..., None] >= 0, np.array([202, 49, 50]), np.array([33, 110, 216]))
    image = Image.fromarray(rgb).convert("RGB")
    tint = Image.fromarray(heat.astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST)
    alpha = Image.fromarray((np.abs(z) * 210).astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST)
    panel = Image.composite(tint, image, alpha)
    if footprint is not None:
        mask = footprint.reshape(PATCH_GRID, PATCH_GRID) >= .2
        padded = np.pad(mask, 1)
        draw = ImageDraw.Draw(panel)
        for y, x in np.argwhere(mask):
            left, top = x * PATCH_SIZE, y * PATCH_SIZE
            right, bottom = left + PATCH_SIZE - 1, top + PATCH_SIZE - 1
            boundaries = ((y, x + 1, (left, top, right, top)),
                          (y + 2, x + 1, (left, bottom, right, bottom)),
                          (y + 1, x, (left, top, left, bottom)),
                          (y + 1, x + 2, (right, top, right, bottom)))
            for adjacent_y, adjacent_x, edge in boundaries:
                if not padded[adjacent_y, adjacent_x]:
                    draw.line(edge, fill="#0bea8b", width=2)
    return panel


def finite_difference(model, layer, inputs, token, vector):
    values = []
    with torch.inference_mode():
        for epsilon in (.03, .01):
            scores = []
            for sign in (-1, 1):
                def perturb(_module, _inputs, output):
                    shift = torch.as_tensor(vector, device=output.device, dtype=output.dtype)
                    edited = output.clone()
                    if token == "cls":
                        edited[0] += sign * epsilon * shift
                    else:
                        edited[1:] += sign * epsilon * shift / PATCH_GRID
                    return edited

                handle = layer.register_forward_hook(perturb)
                try:
                    scores.append(float(model.forward_logits(inputs).item()))
                finally:
                    handle.remove()
            values.append((scores[1] - scores[0]) / (2 * epsilon))
    return values


def visualize_pilot(args, model, provenance, ids, vectors, maps, coverage):
    block = provenance["block"]
    _, _, samples, _, heldout = pilot_inputs()
    row_by_id = {row["sample_id"]: row for row in heldout}
    first_by_subset = {}
    for index, sid in enumerate(ids):
        first_by_subset.setdefault(row_by_id[sid]["subset"], (index, sid))
    originals, change_maps, sensitivity_maps, footprints, examples, checks = [], [], [], [], [], []
    layer = model.get_target_layers()[f"visual.transformer.resblocks.{block}"]
    checked = set()
    for index, sid in first_by_subset.values():
        original = load_rgb_image(samples[sid].path)
        inputs = model.preprocess_tensor(original)
        with capture_blocks(model, (block,), gradients=True) as captured, torch.enable_grad():
            logits = model.forward_logits(inputs)
            (gradient,) = torch.autograd.grad(logits.sum(), (captured[block],))
        g = gradient[:, 0].cpu().numpy()
        sensitivity_maps.append((g[1:] @ vectors[:len(REGIONS)].T).T / PATCH_GRID)
        originals.append(center_crop(original))
        change_maps.append(maps[index])
        footprints.append(coverage[index])
        examples.append(sid)
        label = row_by_id[sid]["label"]
        if label not in checked:
            for vector, (token, region) in zip(vectors, CAV_KEYS):
                reduced = g[0] if token == "cls" else g[1:].sum(axis=0) / PATCH_GRID
                expected = float(reduced @ vector)
                estimates = finite_difference(model, layer, inputs, token, vector)
                error = min(abs(v - expected) for v in estimates)
                if error > .001 + .045 * abs(expected):
                    raise ValueError(f"Finite difference disagreement for {sid}/{token}/{region}: {error}")
                checks.append({"sample_id": sid, "token": token, "region": region, "analytical": expected,
                               "estimate_eps_003": estimates[0], "estimate_eps_001": estimates[1], "error": error})
            checked.add(label)
    projection_limit = max(float(np.quantile(np.abs(change_maps), .98)), 1e-9)
    sensitivity_limit = max(float(np.quantile(np.abs(sensitivity_maps), .98)), 1e-9)
    make_panel(args.output / "patch_maps.png", examples, originals, change_maps, sensitivity_maps, footprints,
               projection_limit, sensitivity_limit)
    write_csv(args.output / "finite_difference.csv", checks)
    return {"examples": examples, "finite_differences": len(checks),
            "projection_limit": projection_limit, "sensitivity_limit": sensitivity_limit}


def make_panel(path, ids, images, projection, sensitivity, coverage, projection_limit, sensitivity_limit):
    side, gap, margin, top = 152, 7, 18, 107
    stride = side + gap
    canvas = Image.new("RGB", (2 * margin + 7 * stride - gap, top + len(ids) * (side + 25) + 28), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    fonts = {size: ImageFont.load_default(size=size) for size in (13, 15, 18, 25)}

    def text(xy, value, size):
        draw.text(xy, value, font=fonts[size], fill="#1b2b3f")

    text((margin, 14), "UnivFD patch maps on held-out faces", 25)
    text((margin + stride, 50), "CAV projection change after the edit", 18)
    text((margin + stride * 4, 50), "Fake-logit sensitivity on the original", 18)
    names = ("Original", "Skin", "Background", "Global", "Skin", "Background", "Global")
    for col, name in enumerate(names):
        text((margin + stride * col, 79), name, 15)
    for row, sid in enumerate(ids):
        y = top + row * (side + 25)
        rgb = images[row]
        outlines = (*coverage[row][:2], None)
        panels = [Image.fromarray(rgb), *(overlay(rgb, p, projection_limit, a) for p, a in zip(projection[row], outlines)),
                  *(overlay(rgb, p, sensitivity_limit) for p in sensitivity[row])]
        for col, panel in enumerate(panels):
            canvas.paste(panel.resize((side, side), Image.Resampling.NEAREST), (margin + col * stride, y))
        text((margin, y + side + 2), sid, 13)
    text((margin, canvas.height - 26), f"Blue negative  |  Red positive  |  Green edit outline  |  Limits ±{projection_limit:.3g} (projection), ±{sensitivity_limit:.3g} (sensitivity)", 13)
    canvas.save(path)


def run_visuals(args, model):
    with np.load(args.output / "pilot.npz", allow_pickle=False) as archive:
        provenance = json.loads(str(archive["provenance"]))
        if provenance["weights_id"] != model.weights_id:
            raise ValueError("Pilot provenance does not match UnivFD weights")
        ids, vectors, maps = archive["heldout_ids"], archive["vectors"], archive["maps"]
        logits, coverage = archive["logits"], archive["coverage"]
    _, _, _, _, heldout = pilot_inputs()
    row_by_id = {row["sample_id"]: row for row in heldout}
    rows = [row_by_id[sid] for sid in ids]
    heldout_summaries(args, rows, logits, maps, coverage)
    info = visualize_pilot(args, model, provenance, ids, vectors, maps, coverage)
    (args.output / "visuals_run.json").write_text(json.dumps(info, indent=2) + "\n")


def run_formal(args, model, samples, rows):
    logits, all_gradients, max_error = load_test_gradients(args, model, samples)
    artifact = args.output / "pilot.npz"
    with np.load(artifact, allow_pickle=False) as archive:
        pilot = json.loads(str(archive["provenance"]))
        vectors, train_ids, heldout_ids = archive["vectors"], archive["train_ids"], archive["heldout_ids"]
    if pilot["weights_id"] != model.weights_id:
        raise ValueError("Pilot weights differ from formal weights")
    if (set(train_ids) | set(heldout_ids)) & {sample.sample_id for sample in samples}:
        raise ValueError("A pilot image is present in formal TCAV")
    gradients = all_gradients[:, BLOCKS.index(pilot["block"])]
    subsets = groups(rows)
    random = np.random.default_rng(RANDOM_SEED).standard_normal((RANDOM_DIRECTIONS, vectors.shape[1]))
    random /= np.linalg.norm(random, axis=1, keepdims=True)
    random_metrics = [summarize(gradients[:, ti] @ random.T) for ti in range(len(TOKENS))]
    summary, tests, sensitivities, controls = [], [], [], []
    for (token, region), vector in zip(CAV_KEYS, vectors):
        prefix = {"block": pilot["block"], "token": token, "region": region}
        ti = TOKENS.index(token)
        gradient = gradients[:, ti].astype(np.float64)
        path = args.output / "controls" / f"{token}_{region}.npz"
        with np.load(path, allow_pickle=False) as archive:
            info = json.loads(str(archive["provenance"]))
            if info["pilot_sha256"] != digest(artifact):
                raise ValueError(f"Controls do not match frozen pilot: {path}")
            bootstrap, permuted = archive["bootstrap"], archive["permuted"]
        matrices = ((vector, (1024,)), (bootstrap, (BOOTSTRAPS, 1024)), (permuted, (PERMUTATIONS, 1024)))
        if any(m.shape != shape or not np.allclose(np.linalg.norm(m, axis=-1), 1, atol=1e-5)
               for m, shape in matrices):
            raise ValueError(f"Invalid CAV dimensions or norms: {token}/{region}")
        values = gradient @ vector
        boot = gradient @ bootstrap.T
        null = summarize(gradient @ permuted.T)
        point = summarize(values)
        random_range = np.quantile(random_metrics[ti], [.025, .975], axis=1).T
        tests.extend({**prefix, "metric": metric, "estimate": measure, "p_value": p,
                      "random_p025": lo, "random_p975": hi}
                     for metric, measure, p, (lo, hi) in zip(METRICS, point, permutation_tests(point, null), random_range))
        controls.extend({**prefix, "permutation": i, **dict(zip(METRICS, estimates))}
                        for i, estimates in enumerate(null.T, 1))
        stability = float(np.median(bootstrap @ vector))
        for (kind, name), ids in subsets.items():
            quantiles = np.quantile(summarize(boot[ids]), [.025, .975], axis=1).T
            bounds = {f"{metric}_{q}": val for metric, estimates in zip(METRICS, quantiles)
                      for q, val in zip(("p025", "p975"), estimates)}
            summary.append({**prefix, "group_type": kind, "group": name, "n": len(ids),
                            **dict(zip(METRICS, summarize(values[ids]))), **bounds,
                            "bootstrap_cosine_median": stability})
        sensitivities.extend({**prefix, **{key: row[key] for key in ("sample_id", "label", "subset", "source")},
                              "fake_logit": logit, "sensitivity": value}
                             for row, logit, value in zip(rows, logits, values))
    for test, adjusted in zip(tests, holm_adjust([test["p_value"] for test in tests])):
        test["holm_p_value"] = adjusted
    write_csv(args.output / "tcav_summary.csv", summary)
    write_csv(args.output / "tcav_permutation_tests.csv", tests)
    write_csv(args.output / "tcav_permutation_metrics.csv", controls)
    write_csv(args.output / "tcav_per_image.csv", sensitivities)
    save_npz(args.output / "random_cavs.npz", vectors=random, seed=RANDOM_SEED)
    info = {**pilot, "test_images": len(rows), "manifest_sha256": digest(MANIFEST), "max_score_diff": max_error,
            "train_pairs": len(train_ids), "heldout_pairs": len(heldout_ids), "pilot_sha256": digest(artifact),
            "torch": str(torch.__version__), "device": str(model.device), "permutations": PERMUTATIONS,
            "group_bootstraps": BOOTSTRAPS, "random_seed": RANDOM_SEED, "gradient_chunks":
                {p.name: digest(p) for p in sorted((args.output / "gradients").glob("*.npz"))}}
    (args.output / "formal_run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"UnivFD formal TCAV complete: {len(rows)} images and {len(vectors)} CAVs", flush=True)


@contextmanager
def capture_blocks(model, blocks, gradients=False):
    captured = {}

    def capture(block):
        def hook(_module, _inputs, output):
            if gradients and block == blocks[0]:
                # Build the graph from the first measured block; the model stays frozen.
                output = output.detach().requires_grad_(True)
            captured[block] = output
            return output
        return hook

    with ExitStack() as stack:
        for block in blocks:
            layer = model.get_target_layers()[f"visual.transformer.resblocks.{block}"]
            stack.callback(layer.register_forward_hook(capture(block)).remove)
        yield captured


def pooled_features(activations):
    """CLIP produces sequence-first activations; keep CLS and spatial means separate."""
    if activations.ndim != 3 or activations.shape[0] != 1 + PATCH_COUNT:
        raise ValueError(f"Expected 257 sequence-first CLIP tokens, got {activations.shape}")
    return torch.stack((activations[1:].mean(dim=0), activations[0]), dim=1)


def pooled_gradients(gradients):
    # Lift a unit patch CAV equally across all patches with a total L2 norm of 1.
    return torch.stack((gradients[1:].sum(dim=0) / PATCH_GRID, gradients[0]), dim=1)


def gradient_chunk(path, samples, stamp):
    with np.load(path, allow_pickle=False) as archive:
        expected = [sample.sample_id for sample in samples]
        if json.loads(str(archive["provenance"])) != stamp or archive["sample_ids"].tolist() != expected:
            raise ValueError(f"Gradient inputs changed for {path}. Use a fresh output directory.")
        logits, gradients = archive["logits"], archive["gradients"]
    if logits.shape != (len(samples),) or gradients.shape != (len(samples), len(BLOCKS), len(TOKENS), 1024):
        raise ValueError(f"Invalid cached gradient shape in {path}")
    if not np.isfinite(logits).all() or not np.isfinite(gradients).all():
        raise ValueError(f"Non-finite cached gradients in {path}")
    return logits, gradients


def gradient_stamp(samples, weights_id):
    return {"version": 1, "weights_id": weights_id, "manifest_sha256": digest(MANIFEST),
            "image_sha256": [digest(sample.path) for sample in samples], "blocks": list(BLOCKS),
            "tokens": list(TOKENS), "torch": str(torch.__version__)}


def collect_gradients(args, model, samples):
    directory = args.output / "gradients"
    directory.mkdir(parents=True, exist_ok=True)
    with capture_blocks(model, BLOCKS, gradients=True) as captured, torch.enable_grad():
        for start in range(0, len(samples), GRADIENT_CHUNK):
            subset = samples[start:start + GRADIENT_CHUNK]
            path = directory / f"{start:04}.npz"
            stamp = gradient_stamp(subset, model.weights_id)
            if path.exists():
                gradient_chunk(path, subset, stamp)
                continue
            batch_logits, batch_gradients = [], []
            for offset in range(0, len(subset), args.batch_size):
                batch = subset[offset:offset + args.batch_size]
                inputs = torch.cat([model.preprocess_tensor(load_rgb_image(sample.path)) for sample in batch])
                logits = model.forward_logits(inputs)
                gradients = torch.autograd.grad(logits.sum(), tuple(captured[b] for b in BLOCKS))
                batch_gradients.append(torch.stack([pooled_gradients(g) for g in gradients], dim=1).cpu().numpy())
                batch_logits.append(logits.detach().cpu().numpy())
                captured.clear()
            save_npz(path, logits=np.concatenate(batch_logits), gradients=np.concatenate(batch_gradients),
                     sample_ids=[sample.sample_id for sample in subset], provenance=json.dumps(stamp))
            print(f"UnivFD test gradients: {start + len(subset)}/{len(samples)}", flush=True)


def load_test_gradients(args, model, samples):
    all_logits, all_gradients = [], []
    for start in range(0, len(samples), GRADIENT_CHUNK):
        subset = samples[start:start + GRADIENT_CHUNK]
        stamp = gradient_stamp(subset, model.weights_id)
        logits, gradients = gradient_chunk(args.output / "gradients" / f"{start:04}.npz", subset, stamp)
        all_logits.append(logits)
        all_gradients.append(gradients)
    logits = np.concatenate(all_logits)
    predictions = {row["sample_id"]: float(row["score_fake"]) for row in read_rows(FORMAL_SCORES)}
    reference = np.array([predictions[sample.sample_id] for sample in samples])
    error = float(np.abs(expit(logits) - reference).max())
    if error > 1e-4:
        raise ValueError(f"Formal UnivFD score mismatch (max probability error {error:.3g})")
    return logits, np.concatenate(all_gradients), error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "gradients", "masks", "pilot", "controls", "visuals", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error("batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    if args.stage in ("masks", "all"):
        prepare_masks(args)
    if args.stage == "masks":
        return
    if args.stage == "controls":
        fit_controls(args)
        return
    model = UnivFDDetector(WEIGHTS, args.device)
    if args.stage in ("pilot", "all"):
        run_pilot(args, model)
    if args.stage in ("all", "visuals"):
        run_visuals(args, model)
    if args.stage in ("all", "gradients", "score"):
        samples, _ = test_inputs(MANIFEST, CAV_DIR, CNN_WEIGHTS)
    if args.stage in ("all", "gradients"):
        collect_gradients(args, model, samples)
    if args.stage == "all":
        fit_controls(args)
    if args.stage in ("all", "score"):
        run_formal(args, model, samples, read_rows(MANIFEST))


if __name__ == "__main__":
    main()
