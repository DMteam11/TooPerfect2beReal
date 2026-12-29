"""Evaluate the frozen skin and background color CAVs on the formal test set."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.color_symmetry_cav import LAYERS, MAX_FIT_ITERATIONS, activate, pair_features
from experiments.features.color_symmetry_pilot import MANIFEST as PILOT_MANIFEST, OUTPUT as PILOT
from experiments.features.color_symmetry_scores import MODELS
from experiments.features.tcav_activations import digest, read_rows
from experiments.features.tcav_compare import bootstrap_indices, write_csv
from experiments.features.tcav_test import MANIFEST, save_npz
from experiments.features.tcav_test_report import METRICS, groups, holm_adjust, load_gradients, summarize
from experiments.features.tcav_univfd import BLOCKS, GRADIENT_CHUNK, TOKENS, fit_direction, gradient_chunk, gradient_stamp
from models.registry import create_model

OUTPUT = Path("results/color_tcav_test")
SCORES = Path("docs/validation/formal_results")
CONCEPTS = {"skin_chroma": ("original", "skin_strong"),
            "background_chroma": ("original", "background_strong")}
TEST_SIZE = 2302
TEST_MANIFEST_SHA256 = "24fedac17b7744076c4380f28be67a635c8475d9986c7ca504db0db3451f3443"
CHUNK = 64
PERMUTATIONS = 999
RANDOM_DIRECTIONS = 199
BOOTSTRAPS = 30
SEED = 20261229


def test_inputs():
    if digest(MANIFEST) != TEST_MANIFEST_SHA256:
        raise ValueError("Formal manifest differs from the audited test input")
    samples = load_manifest(MANIFEST, "test", require_generator=True)
    rows = read_rows(MANIFEST)
    if len(samples) != TEST_SIZE or [s.sample_id for s in samples] != [r["sample_id"] for r in rows]:
        raise ValueError("Expected the audited formal manifest in its original order")
    pilot_info = json.loads((PILOT / "cohort_info.json").read_text())
    if digest(PILOT_MANIFEST) != pilot_info["pilot_manifest_sha256"]:
        raise ValueError("Pilot manifest differs from the one used to train the frozen directions")
    pilot_rows = {r["sample_id"]: r for r in read_rows(PILOT_MANIFEST)}
    cohort = read_rows(PILOT / "cohort.csv")
    training = [pilot_rows[r["sample_id"]] for r in cohort if r["split"] == "train"]
    for key in ("sample_id", "identity_key", "pair_id", "path_orig"):
        if ({r[key] for r in training} & {r[key] for r in rows}) - {""}:
            raise ValueError(f"Pilot CAV training overlaps formal test by {key}")
    test_hashes = {int(r["phash"], 16) for r in rows}
    if any((int(r["phash"], 16) ^ h).bit_count() <= 4 for r in training for h in test_hashes):
        raise ValueError("Pilot CAV training and formal test have a pHash near duplicate")
    return samples, rows


def compare_predictions(name, samples, logits):
    reference = {r["sample_id"]: float(r["score_fake"]) for r in read_rows(SCORES / name / "predictions.csv")}
    # The reference predictions preserve the pre-audit 2,500-image run.
    if not {s.sample_id for s in samples} <= reference.keys():
        raise ValueError(f"Formal prediction reference is missing audited IDs for {name}")
    error = float(np.max(np.abs(expit(logits) - [reference[s.sample_id] for s in samples])))
    if error > 3e-5:
        raise ValueError(f"{name} differs from the formal fake scores (max error {error:.3g})")
    return error


def synthetic_stamp(samples, weights_id):
    return {"manifest_sha256": digest(MANIFEST), "weights_id": weights_id, "layer": LAYERS["syntheticsight"],
            "image_sha256": [digest(s.path) for s in samples], "gradient_lift": "unscaled spatial broadcast",
            "torch": str(torch.__version__)}


def synthetic_chunk(path, samples, stamp):
    with np.load(path, allow_pickle=False) as archive:
        if (archive["sample_ids"].tolist() != [s.sample_id for s in samples]
                or json.loads(str(archive["provenance"])) != stamp):
            raise ValueError(f"Cached SyntheticSight inputs differ: {path}")
        logits, gradients = archive["logits"], archive["gradients"]
    if (logits.shape != (len(samples),) or gradients.shape != (len(samples), 1024)
            or not np.isfinite(logits).all() or not np.isfinite(gradients).all()):
        raise ValueError(f"Invalid SyntheticSight gradients: {path}")
    return logits, gradients


def collect_synthetic(output, samples, batch_size):
    name = "syntheticsight"
    model = create_model(name, weights_path=MODELS[name], device="cpu")
    model.model.requires_grad_(False)
    layer = getattr(model.model, LAYERS[name])
    logits = []
    for start in range(0, len(samples), CHUNK):
        subset = samples[start:start + CHUNK]
        path = output / "syntheticsight_gradients" / f"{start:04}.npz"
        stamp = synthetic_stamp(subset, model.weights_id)
        if not path.exists():
            chunk_logits, chunk_gradients = [], []
            for offset in range(0, len(subset), batch_size):
                images = [load_rgb_image(s.path) for s in subset[offset:offset + batch_size]]
                _, batch_logits, gradients = activate(model, layer, images, differentiate=True)
                chunk_logits.append(batch_logits)
                chunk_gradients.append(gradients[:, 0])
            save_npz(path, sample_ids=[s.sample_id for s in subset], logits=np.concatenate(chunk_logits),
                     gradients=np.concatenate(chunk_gradients), provenance=json.dumps(stamp))
        results, _ = synthetic_chunk(path, subset, stamp)
        logits.append(results)
        print(f"SyntheticSight formal gradients: {start + len(subset)}/{len(samples)}", flush=True)
    print(f"SyntheticSight max reference score difference: {compare_predictions(name, samples, np.concatenate(logits)):.3g}")


def frozen_features(name, cohort):
    archive_path = PILOT / f"{name}.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        if (str(archive["cohort_sha256"]) != digest(PILOT / "cohort.csv")
                or list(archive["sample_ids"]) != [r["sample_id"] for r in cohort]):
            raise ValueError(f"The frozen {name} CAV inputs differ from the Pilot cohort")
        return archive["features"], archive["representations"].tolist(), str(archive["weights_id"])


def freeze_controls(output):
    """Use only the original Pilot training activations for control fits."""
    cohort = read_rows(PILOT / "cohort.csv")
    info = json.loads((PILOT / "analysis_info.json").read_text())
    if digest(PILOT / "cohort.csv") != info["cohort_sha256"]:
        raise ValueError("Pilot cohort differs from the one used to freeze the main CAVs")
    train = [i for i, row in enumerate(cohort) if row["split"] == "train"]
    groups, inverse = np.unique([cohort[i]["group"] for i in train], return_inverse=True)
    flips = np.random.default_rng(SEED).integers(0, 2, (PERMUTATIONS, len(groups)), dtype=bool)
    draws = bootstrap_indices(cohort, train, np.random.default_rng(SEED + 1), BOOTSTRAPS)
    random_rng = np.random.default_rng(SEED + 2)

    for name in MODELS:
        features, representations, weights = frozen_features(name, cohort)
        for i, representation in enumerate(representations):
            original_path = PILOT / f"directions_{name}_{representation}.npz"
            path = output / "controls" / f"{name}_{representation}.npz"
            stamp = {"pilot_cohort_sha256": info["cohort_sha256"], "pilot_analysis_sha256": digest(PILOT / "analysis_info.json"),
                     "pilot_features_sha256": digest(PILOT / f"{name}.npz"), "pilot_cavs_sha256": digest(original_path),
                     "permutations": PERMUTATIONS, "random_directions": RANDOM_DIRECTIONS, "bootstraps": BOOTSTRAPS,
                     "seed": SEED, "l2": info["l2"], "weights_id": weights, "concepts": list(CONCEPTS)}
            dim = features.shape[-1]
            random_vectors = random_rng.standard_normal((RANDOM_DIRECTIONS, dim))
            random_vectors /= np.linalg.norm(random_vectors, axis=1, keepdims=True)
            if path.exists():
                with np.load(path, allow_pickle=False) as archive:
                    if json.loads(str(archive["provenance"])) != stamp:
                        raise ValueError(f"Stale Pilot control fits: {path}")
                continue

            def fit(pairs):
                return fit_direction(pairs, info["l2"], max_iterations=MAX_FIT_ITERATIONS)[0]

            arrays = {"random": random_vectors, "train_groups": groups, "group_flips": flips}
            with np.load(original_path, allow_pickle=False) as archive:
                for concept, variants in CONCEPTS.items():
                    pairs = pair_features(features[:, :, i], variants)
                    main = archive[concept]
                    np.testing.assert_allclose(fit(pairs[train]), main, atol=1e-9, rtol=1e-7)
                    arrays[concept] = main
                    arrays[f"{concept}_bootstrap"] = np.stack([fit(pairs[draw]) for draw in draws])
                    permuted_cavs = []
                    for mask in flips:
                        permuted = pairs[train].copy()
                        swap = mask[inverse]
                        permuted[swap] = permuted[swap, ::-1]
                        permuted_cavs.append(fit(permuted))
                    arrays[f"{concept}_permutation"] = np.stack(permuted_cavs)
                    print(f"Pilot controls fitted: {name} {representation} {concept}", flush=True)
            save_npz(path, provenance=json.dumps(stamp), **arrays)


def formal_gradients(output, name, samples, weights_id):
    """Validate the provenance of each gradient cache before using it."""
    if name == "cnndetection":
        path = Path("results/tcav_test/gradients.npz")
        arrays, logits, stamp = load_gradients(path, samples, MANIFEST, MODELS[name])
        image_digest = hashlib.sha256()
        for sample in samples:
            image_digest.update(bytes.fromhex(digest(sample.path)))
        if (stamp["weights_id"] != weights_id or stamp["torch"] != str(torch.__version__)
                or stamp["ordered_image_digest_sha256"] != image_digest.hexdigest()
                or stamp["lift"] != "uniform spatial broadcast of unit channel CAV divided by sqrt(H*W)"):
            raise ValueError("CNNDetection formal gradient provenance differs from this run")
        # On 256x256 inputs, layer2 is 32x32. Undo the prior unit spatial lift to match Pilot.
        return logits, {"layer2": arrays["layer2"] * 32}, {str(path): digest(path)}

    if name == "univfd":
        root = Path("results/tcav_univfd")
        registered = json.loads((root / "formal_run.json").read_text())["gradient_chunks"]
        read_chunk, stamp_for, size = gradient_chunk, gradient_stamp, GRADIENT_CHUNK
    else:
        root = output
        registered = None
        read_chunk, stamp_for, size = synthetic_chunk, synthetic_stamp, CHUNK
    logits, gradients, inputs = [], [], {}
    for start in range(0, len(samples), size):
        subset = samples[start:start + size]
        directory = "gradients" if name == "univfd" else "syntheticsight_gradients"
        path = root / directory / f"{start:04}.npz"
        inputs[str(path)] = digest(path)
        if registered is not None and inputs[str(path)] != registered[path.name]:
            raise ValueError(f"Registered UnivFD gradient digest differs: {path}")
        z, grad = read_chunk(path, subset, stamp_for(subset, weights_id))
        logits.append(z)
        gradients.append(grad)
    pooled = np.concatenate(gradients).astype(np.float64)
    arrays = ({f"block17_{token}": pooled[:, BLOCKS.index(17), TOKENS.index(token)] for token in TOKENS}
              if name == "univfd" else {"layer3": pooled})
    return np.concatenate(logits), arrays, inputs


def summarize_controls(model, representation, gradient, control_path, grouping, samples, rows, logits):
    summary, per_image, null_rows = [], [], []
    with np.load(control_path, allow_pickle=False) as archive:
        for concept in CONCEPTS:
            real = gradient @ archive[concept]
            bootstrap = gradient @ archive[f"{concept}_bootstrap"].T
            permutations = gradient @ archive[f"{concept}_permutation"].T
            random = gradient @ archive["random"].T
            identifiers = {"model": model, "representation": representation, "concept": concept}
            for sample, row, logit, derivative in zip(samples, rows, logits, real):
                per_image.append({**identifiers, "sample_id": sample.sample_id, "subset": row["subset"],
                                  "label": sample.label, "original_fake_logit": logit, "directional_derivative": derivative})
            for (group_type, group), selected in grouping.items():
                estimates = summarize(real[selected])
                controls = {"bootstrap": summarize(bootstrap[selected]),
                            "permuted": summarize(permutations[selected]), "random": summarize(random[selected])}
                quantiles = {key: np.quantile(values, [0.025, 0.975], axis=1) for key, values in controls.items()}
                p = ["", "", ""]
                if group_type == "all":
                    shuffled = controls["permuted"]
                    counts = (permutations[selected] > 0).sum(axis=0)
                    observed_count = (real[selected] > 0).sum()
                    half = len(selected) / 2
                    exceed = [np.sum(np.abs(counts - half) >= abs(observed_count - half)),
                              np.sum(np.abs(shuffled[1]) >= abs(estimates[1])),
                              np.sum(shuffled[2] >= estimates[2])]
                    p = (1 + np.array(exceed)) / (PERMUTATIONS + 1)
                    for key in ("permuted", "random"):
                        for i, metrics in enumerate(controls[key].T, start=1):
                            null_rows.append({**identifiers, "control": key, "direction_id": i,
                                              **dict(zip(METRICS, metrics))})
                for i, metric in enumerate(METRICS):
                    row = {**identifiers, "group_type": group_type, "group": group, "n": len(selected),
                           "metric": metric, "estimate": estimates[i], "permutation_p": p[i], "holm_p": ""}
                    for key, values in quantiles.items():
                        row[f"{key}_p025"], row[f"{key}_p975"] = values[:, i]
                    summary.append(row)
    return summary, per_image, null_rows


def score(output, samples, rows):
    cohort = read_rows(PILOT / "cohort.csv")
    grouping = groups(rows)
    summary, per_image, null_rows = [], [], []
    provenance = {"manifest_sha256": digest(MANIFEST), "n_test": len(samples),
                  "n_cav_train": sum(row["split"] == "train" for row in cohort),
                  "n_permuted": PERMUTATIONS, "n_random": RANDOM_DIRECTIONS, "n_bootstraps": BOOTSTRAPS,
                  "seed": SEED, "holm_family": "eight all-test concept/representation comparisons per metric",
                  "models": {}}
    for name in MODELS:
        _, representations, weights_id = frozen_features(name, cohort)
        logits, gradients, cache_hashes = formal_gradients(output, name, samples, weights_id)
        model_info = {"weights_id": weights_id, "gradient_artifacts": cache_hashes,
                      "max_reference_probability_error": compare_predictions(name, samples, logits), "controls": {}}
        for rep in representations:
            path = output / "controls" / f"{name}_{rep}.npz"
            frozen = PILOT / f"directions_{name}_{rep}.npz"
            with np.load(path, allow_pickle=False) as archive:
                stamp = json.loads(str(archive["provenance"]))
                expected = {"pilot_cavs_sha256": digest(frozen), "pilot_cohort_sha256": digest(PILOT / "cohort.csv"),
                            "permutations": PERMUTATIONS, "random_directions": RANDOM_DIRECTIONS,
                            "bootstraps": BOOTSTRAPS, "weights_id": weights_id, "concepts": list(CONCEPTS)}
                for key, value in expected.items():
                    if stamp.get(key) != value:
                        raise ValueError(f"Control provenance differs for {path}: {key}")
                vector_counts = {"random": (RANDOM_DIRECTIONS,)}
                for concept in CONCEPTS:
                    vector_counts.update({concept: (), f"{concept}_permutation": (PERMUTATIONS,),
                                          f"{concept}_bootstrap": (BOOTSTRAPS,)})
                for key, shape in vector_counts.items():
                    vectors = archive[key]
                    if vectors.shape != (*shape, gradients[rep].shape[1]):
                        raise ValueError(f"Direction dimensions differ: {rep} {key}")
                    np.testing.assert_allclose(np.linalg.norm(vectors, axis=-1), 1, rtol=1e-6, atol=0)
            estimates, differentials, trials = summarize_controls(
                name, rep, gradients[rep], path, grouping, samples, rows, logits
            )
            summary.extend(estimates)
            per_image.extend(differentials)
            null_rows.extend(trials)
            model_info["controls"][rep] = digest(path)
            print(f"Formal TCAV scored: {name} {rep} ({len(samples)} originals)", flush=True)
        provenance["models"][name] = model_info
    for metric in METRICS:
        family = [row for row in summary if row["group_type"] == "all" and row["metric"] == metric]
        for row, value in zip(family, holm_adjust([row["permutation_p"] for row in family])):
            row["holm_p"] = value
    write_csv(output / "formal_summary.csv", summary)
    write_csv(output / "directional_derivatives.csv", per_image)
    write_csv(output / "reference_direction_metrics.csv", null_rows)
    (output / "run_info.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gradients", "controls", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    if args.stage == "controls":
        freeze_controls(args.output)
    else:
        samples, rows = test_inputs()
        if args.stage == "gradients":
            collect_synthetic(args.output, samples, args.batch_size)
        else:
            score(args.output, samples, rows)


if __name__ == "__main__":
    main()
