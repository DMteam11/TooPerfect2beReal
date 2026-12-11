"""Run paired whole-image blur and fit CNNDetection layer2 blur CAVs."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, laplace
from scipy.special import expit
from skimage.color import rgb2gray
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.tcav_activations import FILTER_PARAMETERS, digest, read_rows
from experiments.features.tcav_compare import bootstrap_indices, fit, write_csv
from experiments.features.tcav_test import CAV_DIR, LAYERS, MANIFEST, OUTPUT as TEST_OUTPUT, WEIGHTS
from experiments.features.tcav_test import frozen_inputs, save_npz, test_inputs
from experiments.features.tcav_test_controls import PERMUTATIONS, SEED
from experiments.features.tcav_test_report import (
    METRICS, groups, holm_adjust, load_gradients, permutation_tests, read_controls,
    summarize, validate_vectors, write_sensitivities,
)
from models.cnndetection import CNNDetection


OUTPUT = Path("results/tcav_global_blur")
PILOT_MANIFEST = Path("data/pilot_manifest.csv")
LOCAL_RESULTS = Path("results/tcav_intervention/per_image.csv")
GAUSSIAN_SIGMAS = (0.75, 1.5, 3.0)
GAUSSIAN_LEVELS = ("gaussian_light", "gaussian_medium", "gaussian_strong")
FREQUENCY_LEVELS = ("frequency_light", "frequency_medium", "frequency_strong")
TEST_LEVELS = (*GAUSSIAN_LEVELS, "frequency_strong")
TRAINING_LEVELS = {"gaussian": "gaussian_medium", "frequency": "frequency_strong"}
LAYER = "layer2"
BOOTSTRAP_SEED = 20261210


def variants(rgb, levels):
    """Each level starts from the same fixed-size original, before model preprocessing."""
    if rgb.shape != (256, 256, 3):
        raise ValueError(f"Blur strengths are defined for 256x256 RGB images, got {rgb.shape}")
    result = {"original": rgb}
    pixels = rgb.astype(np.float32)
    for level, sigma in zip(GAUSSIAN_LEVELS, GAUSSIAN_SIGMAS):
        if level in levels:
            blurred = gaussian_filter(pixels, (sigma, sigma, 0), mode="reflect")
            result[level] = np.rint(blurred).astype(np.uint8)
    if any(level in levels for level in FREQUENCY_LEVELS):
        lum = rgb2gray(rgb).astype(np.float32)
        for level, amount in zip(FREQUENCY_LEVELS, (0.35, 0.65, 1.0)):
            if level not in levels:
                continue
            strength = "strong" if level == "frequency_strong" else "light_medium"
            fine, coarse = FILTER_PARAMETERS["frequency"][strength]
            delta = gaussian_filter(lum, coarse) - gaussian_filter(lum, fine)
            result[level] = np.clip(np.rint(pixels + 255 * amount * delta[..., None]),
                                    0, 255).astype(np.uint8)
    return result


def laplacian_variance(rgb):
    return float(laplace(rgb2gray(rgb))[1:-1, 1:-1].var())


@contextmanager
def capture_layer(model):
    captured = []

    def hook(_module, _inputs, output):
        captured.append(output.mean(dim=(-2, -1)).cpu().numpy())

    handle = getattr(model.model, LAYER).register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


def predict(model, tensors, batch_size):
    for start in range(0, len(tensors), batch_size):
        yield model.forward_logits(torch.cat(tensors[start:start + batch_size])).cpu().numpy()


def image_chunks(samples, rows, size):
    for start in range(0, len(samples), size):
        yield zip(samples[start:start + size], rows[start:start + size])


def paired_run(args, model, samples, rows, baseline_logits, gradient_info):
    ordered_images = hashlib.sha256()
    per_image = []
    original_logits = []
    with torch.inference_mode():
        for chunk in image_chunks(samples, rows, args.batch_size):
            tensors, measurements = [], []
            for sample, row in chunk:
                ordered_images.update(bytes.fromhex(digest(sample.path)))
                images = variants(load_rgb_image(sample.path), TEST_LEVELS)
                ordered = [images[level] for level in ("original", *TEST_LEVELS)]
                tensors.extend(model.preprocess_tensor(image) for image in ordered)
                measurements.append((row, [laplacian_variance(image) for image in ordered]))
            logits = np.concatenate(list(predict(model, tensors, args.batch_size)))
            if not np.isfinite(logits).all():
                raise ValueError("Non-finite blur inference score")
            for (row, variances), scores in zip(measurements, logits.reshape(-1, 1 + len(TEST_LEVELS))):
                original, *edited = map(float, scores)
                original_logits.append(original)
                for level, score, after in zip(TEST_LEVELS, edited, variances[1:]):
                    per_image.append({**{key: row[key] for key in ("sample_id", "label", "source", "subset")},
                                      "condition": level, "original_logit": original,
                                      "edited_logit": score, "delta_logit": score - original,
                                      "laplacian_original": variances[0], "laplacian_edited": after})
            completed = len(original_logits)
            if completed % (args.batch_size * 20) == 0 or completed == len(samples):
                print(f"Paired blur: {completed}/{len(samples)} test images", flush=True)
    if ordered_images.hexdigest() != gradient_info["ordered_image_digest_sha256"]:
        raise ValueError("Test images differ from the inputs used for the cached gradients")
    error = float(np.max(np.abs(np.array(original_logits) - baseline_logits)))
    if error > 1e-3:
        raise ValueError(f"Original-image logits differ from the gradient run (max absolute error {error})")
    write_csv(args.output / "per_image.csv", per_image)
    comparisons = local_comparisons(per_image, args.local_results)
    write_csv(args.output / "paired_summary.csv", paired_summary(rows, per_image, comparisons))
    write_csv(args.output / "frequency_matched.csv", comparisons)
    return {"test_images": len(samples), "matched_images": len(comparisons),
            "original_logit_max_abs_error": error, "test_image_sha256": ordered_images.hexdigest()}


def local_comparisons(per_image, local_results):
    whole_image = {row["sample_id"]: row for row in per_image if row["condition"] == "frequency_strong"}
    by_region = {region: {} for region in ("skin", "background")}
    for row in read_rows(local_results):
        if row["status"] == "ok" and row["method"] == "frequency":
            region, sid = row["region"], row["sample_id"]
            if sid not in whole_image or sid in by_region[region]:
                raise ValueError(f"Unexpected or duplicate local frequency sample: {sid}/{region}")
            if abs(float(row["original_logit"]) - whole_image[sid]["original_logit"]) > 1e-3:
                raise ValueError(f"Local and global original logits disagree for {sid}")
            by_region[region][sid] = row
    if not by_region["skin"] or by_region["skin"].keys() != by_region["background"].keys():
        raise ValueError("Local frequency skin and background memberships differ")
    result = []
    for sid, skin_row in by_region["skin"].items():
        global_row = whole_image[sid]
        result.append({**{key: global_row[key] for key in ("sample_id", "label", "source", "subset")},
                       "global_delta_logit": global_row["delta_logit"],
                       "skin_delta_logit": float(skin_row["delta_logit"]),
                       "background_delta_logit": float(by_region["background"][sid]["delta_logit"])})
    return result


def paired_summary(rows, per_image, comparisons):
    summary = []
    by_level = {level: [row for row in per_image if row["condition"] == level] for level in TEST_LEVELS}
    for (kind, name), indices in groups(rows).items():
        for level, entries in by_level.items():
            selected = [entries[i] for i in indices]
            before = np.array([row["original_logit"] for row in selected])
            after = np.array([row["edited_logit"] for row in selected])
            valid = [row for row in selected if row["laplacian_original"] > 0]
            ratios = [row["laplacian_edited"] / row["laplacian_original"] for row in valid]
            summary.append({"condition": level, "population": "all_test", "group_type": kind,
                            "group": name, **score_change(after - before),
                            "mean_delta_probability": float(np.mean(expit(after) - expit(before))),
                            "laplacian_n": len(ratios), "median_laplacian_ratio": float(np.median(ratios))})
    for (kind, name), indices in groups(comparisons).items():
        for region in ("global", "skin", "background"):
            delta = np.array([comparisons[i][f"{region}_delta_logit"] for i in indices])
            summary.append({"condition": f"frequency_{region}", "population": "matched_local",
                            "group_type": kind, "group": name, **score_change(delta)})
    return summary


def score_change(delta):
    return {"n": len(delta), "positive_fraction": float(np.mean(delta > 0)),
            "mean_delta_logit": float(np.mean(delta)), "median_delta_logit": float(np.median(delta))}


def extract_pilot(args, model, extraction, pilot_rows):
    samples = {sample.sample_id: sample for sample in load_manifest(PILOT_MANIFEST, "pilot", require_generator=True)}
    activation_rows = []
    levels = (*GAUSSIAN_LEVELS, *FREQUENCY_LEVELS)
    pilot_samples = [samples[row["sample_id"]] for row in pilot_rows]
    with torch.inference_mode(), capture_layer(model) as captured:
        for chunk in image_chunks(pilot_samples, pilot_rows, args.batch_size):
            tensors = []
            for sample, row in chunk:
                if digest(sample.path) != extraction["images"][sample.sample_id]:
                    raise ValueError(f"Pilot image differs from the frozen extraction: {sample.sample_id}")
                images = variants(load_rgb_image(sample.path), levels)
                tensors.extend(model.preprocess_tensor(images[level]) for level in ("original", *levels))
            for _ in predict(model, tensors, args.batch_size):
                pass
            activation_rows.append(np.concatenate(captured).reshape(-1, 1 + len(levels), LAYERS[LAYER]))
            captured.clear()
    activations = np.concatenate(activation_rows)
    if not np.isfinite(activations).all():
        raise ValueError("Non-finite pilot activations")
    return dict(zip(("original", *levels), activations.swapaxes(0, 1)))


def fit_directions(args, model, index, extraction):
    if digest(PILOT_MANIFEST) != extraction["files"][str(PILOT_MANIFEST)]:
        raise ValueError("Pilot manifest differs from the frozen extraction")
    split_rows = read_rows(args.cav_dir / "split.csv")
    matched = {row["sample_id"] for row in read_rows(args.test_dir / "background_pilot_matches.csv")
               if row["included"] == "True"}
    train = [row for row in split_rows if row["train_mixed"] == "True" and row["sample_id"] in matched]
    holdout = [row for row in split_rows if row["split"] == "heldout" and row["eligible"] == "True"]
    if not train or not holdout or {row["sample_id"] for row in train} != matched:
        raise ValueError("The pilot training or holdout membership is invalid")
    if {row["group"] for row in train} & {row["group"] for row in holdout}:
        raise ValueError("Pilot train and holdout share an image group")
    activations = extract_pilot(args, model, extraction, train + holdout)
    print(f"Blur pilot: {len(train)} training pairs, {len(holdout)} held-out pairs", flush=True)
    indices = np.arange(len(train))
    draws = bootstrap_indices(train, indices, np.random.default_rng(BOOTSTRAP_SEED), count=30)
    _, group_index = np.unique([row["group"] for row in train], return_inverse=True)
    swaps = np.random.default_rng(SEED).integers(2, size=(PERMUTATIONS, max(group_index) + 1), dtype=np.int8)
    vectors, resamples, nulls, validation, projections = {}, {}, {}, {}, []
    settings = {key: index[key] for key in ("epochs", "l2")}
    for method, training_level in TRAINING_LEVELS.items():
        levels = GAUSSIAN_LEVELS if method == "gaussian" else FREQUENCY_LEVELS
        fitting_levels = ("original", *(level for level in levels if level != training_level), training_level)
        data = np.stack([activations[level] for level in fitting_levels], axis=1)
        cav, raw, intercept, _ = fit(data, indices, **settings)
        vectors[method] = validate_vectors(cav, LAYER, method)
        resamples[method] = np.stack([fit(data, draw, **settings)[0] for draw in draws])
        null = []
        for flip in swaps[:, group_index].astype(bool):
            permuted = data[:len(train)].copy()
            permuted[flip] = permuted[flip][:, [3, 1, 2, 0]]
            null.append(fit(permuted, indices, **settings)[0])
            if len(null) % 50 == 0 or len(null) == PERMUTATIONS:
                print(f"Blur permutations ({method}): {len(null)}/{PERMUTATIONS}", flush=True)
        nulls[method] = np.stack(null)
        validation[method] = {}
        original = activations["original"][len(train):]
        edited = activations[training_level][len(train):]
        accuracy = ((original @ raw + intercept <= 0).sum() + (edited @ raw + intercept > 0).sum()) / (2 * len(holdout))
        for prefix, check_levels in (("gaussian", GAUSSIAN_LEVELS), ("frequency", FREQUENCY_LEVELS)):
            values = np.stack([activations[level][len(train):] @ cav for level in ("original", *check_levels)], axis=1)
            validation[method][prefix] = {"strictly_increasing": int(np.all(np.diff(values, axis=1) > 0, axis=1).sum()),
                                          "strong_above_original": int((values[:, -1] > values[:, 0]).sum())}
            for row, values_row in zip(holdout, values):
                projections.append({"sample_id": row["sample_id"], "subset": row["subset"], "cav": method,
                                    "filter": prefix, **dict(zip(("original", "light", "medium", "strong"), values_row))})
        validation[method].update(heldout_accuracy=float(accuracy), training_level=training_level,
                                  bootstrap_cosine_median=float(np.median(resamples[method] @ cav)))
    write_csv(args.output / "pilot_projections.csv", projections)
    save_npz(args.output / "cavs.npz", **vectors,
             **{f"{method}_bootstrap": values for method, values in resamples.items()},
             **{f"{method}_permuted": values for method, values in nulls.items()},
             train_ids=[row["sample_id"] for row in train], heldout_ids=[row["sample_id"] for row in holdout],
             group_flips=swaps)
    return vectors, resamples, nulls, {"train_pairs": len(train), "heldout_pairs": len(holdout), "validation": validation}


def score_tcav(args, rows, gradients, logits, vectors, resamples, nulls):
    gradient = gradients[LAYER]
    index_hash = digest(args.cav_dir / "cav_index.json")
    _, matched, _, _ = read_controls(args.test_dir, index_hash, "frequency", (LAYER,))
    baselines = {concept: vector for name, concept, _, vector, _ in matched if name.startswith(f"{LAYER}/")}
    with np.load(args.test_dir / "random_cavs.npz", allow_pickle=False) as archive:
        provenance = json.loads(str(archive["provenance"]))
        if provenance["gradient_artifact_sha256"] != digest(args.test_dir / "gradients.npz"):
            raise ValueError("Random directions were scored against different gradients")
        random = validate_vectors(archive[LAYER], LAYER, "random")
    data = {**{f"global_{method}": vector for method, vector in vectors.items()}, **baselines}
    evaluations = [(f"{LAYER}/{name}", name, gradient @ vector) for name, vector in data.items()]
    write_sensitivities(args.output / "sensitivities.csv", rows, logits, evaluations)
    random_values = gradient @ random.T
    results, tests, null_rows = [], [], []
    for name, vector in data.items():
        method = name.removeprefix("global_")
        if name.startswith("global_"):
            bootstrap = gradient @ resamples[method].T
            permutation = gradient @ nulls[method].T
            observed, shuffled = summarize(gradient @ vector), summarize(permutation)
            rng = summarize(random_values)
            tests.extend({"cav": name, "metric": metric, "p_value": p,
                          "random_p025": lo, "random_p975": hi}
                         for metric, p, (lo, hi) in zip(METRICS, permutation_tests(observed, shuffled),
                                                        np.quantile(rng, [.025, .975], axis=1).T))
            null_rows.extend({"cav": name, "permutation": i, **dict(zip(METRICS, estimates))}
                             for i, estimates in enumerate(shuffled.T, 1))
        for (kind, group), ids in groups(rows).items():
            score = summarize(gradient[ids] @ vector)
            entry = {"cav": name, "group_type": kind, "group": group, "n": len(ids), **dict(zip(METRICS, score))}
            if name.startswith("global_"):
                lo, hi = np.quantile(summarize(bootstrap[ids])[0], [.025, .975])
                entry.update(tcav_score_bootstrap_p025=lo, tcav_score_bootstrap_p975=hi)
            results.append(entry)
    for row, adjusted in zip(tests, holm_adjust([row["p_value"] for row in tests])):
        row["holm_p_value"] = adjusted
    write_csv(args.output / "tcav_summary.csv", results)
    write_csv(args.output / "tcav_permutation_tests.csv", tests)
    write_csv(args.output / "tcav_permutation_metrics.csv", null_rows)
    return {name: float(vectors["frequency"] @ vector) for name, vector in baselines.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "paired", "tcav"), nargs="?", default="all")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cav-dir", type=Path, default=CAV_DIR)
    parser.add_argument("--test-dir", type=Path, default=TEST_OUTPUT)
    parser.add_argument("--local-results", type=Path, default=LOCAL_RESULTS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    samples, rows = test_inputs(MANIFEST, args.cav_dir, WEIGHTS)
    gradients_path = args.test_dir / "gradients.npz"
    gradients, logits, gradient_info = load_gradients(gradients_path, samples, MANIFEST, WEIGHTS)
    model = CNNDetection(weights_path=WEIGHTS, device="cpu")
    provenance = {"script_sha256": digest(Path(__file__)), "manifest_sha256": digest(MANIFEST),
                  "weights_id": model.weights_id, "gradient_sha256": digest(gradients_path),
                  "gaussian_sigmas_px": GAUSSIAN_SIGMAS, "frequency_parameters": FILTER_PARAMETERS["frequency"],
                  "layer": LAYER, "threads": args.threads, "batch_size": args.batch_size,
                  "torch": str(torch.__version__)}
    if args.stage in ("all", "paired"):
        result = paired_run(args, model, samples, rows, logits, gradient_info)
        info = {**provenance, **result, "local_results_sha256": digest(args.local_results)}
        (args.output / "paired_run.json").write_text(json.dumps(info, indent=2) + "\n")
    if args.stage in ("all", "tcav"):
        index = frozen_inputs(args.cav_dir)
        extraction = json.loads((args.cav_dir / "extraction_inputs.json").read_text())
        vectors, resamples, nulls, result = fit_directions(args, model, index, extraction)
        cosines = score_tcav(args, rows, gradients, logits, vectors, resamples, nulls)
        info = {**provenance, **result, "l2": index["l2"], "epochs": index["epochs"],
                "pilot_manifest_sha256": digest(PILOT_MANIFEST), "split_sha256": index["split_sha256"],
                "matched_pilot_files_sha256": digest(args.test_dir / "background_pilot_matches.csv"),
                "group_bootstraps": 30, "group_permutations": PERMUTATIONS,
                "bootstrap_seed": BOOTSTRAP_SEED, "permutation_seed": SEED,
                "matched_frequency_cav_cosines": cosines}
        (args.output / "tcav_run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
