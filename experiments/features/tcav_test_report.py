"""Aggregate formal test directional derivatives and pilot-control comparisons."""

import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from experiments.features.tcav_activations import digest
from experiments.features.tcav_compare import DOMAINS, write_csv
from experiments.features.tcav_test import LAYERS, frozen_inputs, save_npz

METRICS = ("tcav_score", "mean_sensitivity", "absolute_sensitivity")
RANDOM_CAV_COUNT = 199
RANDOM_CAV_SEED = 20261206


def summarize(sensitivities):
    """Summarize one or more directions along the sample axis (axis zero)."""
    return np.array([(sensitivities > 0).mean(axis=0),
                     sensitivities.mean(axis=0),
                     np.abs(sensitivities).mean(axis=0)])


def groups(rows):
    grouping = defaultdict(list)
    for i, row in enumerate(rows):
        groups_for_row = (("all", "all"), ("label", "real" if row["label"] == "0" else "fake"),
                          ("source", row["source"]), ("subset", row["subset"]))
        for group in groups_for_row:
            grouping[group].append(i)
    return {key: np.array(indices) for key, indices in grouping.items()}


def write_random_baseline(output, gradients, grouping, gradient_hash):
    """Score isotropic unit directions in the same channel space as the trained CAVs."""
    rng = np.random.default_rng(RANDOM_CAV_SEED)
    vectors, records, intervals = {}, [], []
    for layer, gradient in gradients.items():
        directions = rng.standard_normal((RANDOM_CAV_COUNT, gradient.shape[1]))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        vectors[layer] = directions
        sensitivities = gradient @ directions.T
        for (group_type, group), ids in grouping.items():
            estimates = summarize(sensitivities[ids])
            identifiers = {"layer": layer, "group_type": group_type, "group": group, "n": len(ids)}
            records.extend({**identifiers, "random_cav_id": i, **dict(zip(METRICS, values))}
                           for i, values in enumerate(estimates.T, start=1))
            quantiles = np.quantile(estimates, [.025, .5, .975], axis=1).T
            intervals.extend({**identifiers, "metric": metric, "random_cavs": RANDOM_CAV_COUNT,
                              "p025": lo, "median": median, "p975": hi}
                             for metric, (lo, median, hi) in zip(METRICS, quantiles))

    metadata = {
        "seed": RANDOM_CAV_SEED,
        "count_per_layer": RANDOM_CAV_COUNT,
        "dimensions": LAYERS,
        "method": "independent standard Gaussian directions, L2-normalized per vector",
        "quantiles": [.025, .5, .975],
        "gradient_artifact_sha256": gradient_hash,
    }
    archive = output / "random_cavs.npz"
    save_npz(archive, provenance=json.dumps(metadata), **vectors)
    write_csv(output / "random_cav_metrics.csv", records)
    write_csv(output / "random_cav_summary.csv", intervals)
    return {**metadata, "cavs_sha256": digest(archive)}


def validate_vectors(vectors, layer, label):
    if (vectors.shape[-1:] != (LAYERS[layer],) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=-1), 1, rtol=1e-5, atol=0)):
        raise ValueError(f"Invalid normalized CAVs for {label}")
    return vectors.astype(np.float64)


def load_gradients(path, samples, manifest, weights):
    with np.load(path, allow_pickle=False) as archive:
        provenance = json.loads(str(archive["provenance"]))
        expected = {"split": "test", "target": "fake logit", "manifest_sha256": digest(manifest)}
        if any(provenance[key] != value for key, value in expected.items()):
            raise ValueError("Gradient provenance does not match formal test inputs")
        if provenance["weights_id"].split(" sha256:")[-1] != digest(weights):
            raise ValueError("Gradient checkpoint does not match the requested weights")
        if not np.array_equal(archive["sample_ids"], [sample.sample_id for sample in samples]):
            raise ValueError("Gradient sample IDs differ from formal test order")
        gradients = {layer: archive[layer].astype(np.float64) for layer in LAYERS}
        logits = archive["fake_logit"]
    for layer, gradient in gradients.items():
        if gradient.shape != (len(samples), LAYERS[layer]) or not np.isfinite(gradient).all():
            raise ValueError(f"Invalid reduced test gradients for {layer}")
    if logits.shape != (len(samples),) or not np.isfinite(logits).all():
        raise ValueError("Invalid test logits")
    return gradients, logits, provenance


def frozen_directions(cav_dir):
    frozen = frozen_inputs(cav_dir)
    expected = {"/".join(key) for key in product(LAYERS, DOMAINS, ("bilateral", "frequency"))}
    entries = frozen["cavs"]
    if len(entries) != len(expected) or {entry["name"] for entry in entries} != expected:
        raise ValueError("Expected exactly the 18 frozen skin CAVs")
    for entry in entries:
        name = entry["name"]
        layer = name.split("/")[0]
        path = cav_dir / Path(entry["cav_file"]).name
        if digest(path) != entry["cav_sha256"]:
            raise ValueError(f"Frozen direction digest mismatch: {name}")
        with np.load(path, allow_pickle=False) as archive:
            vector = archive["cav"]
            bootstraps = archive["bootstrap_cavs"]
        if vector.ndim != 1 or len(bootstraps) != 30 or bootstraps.ndim != 2:
            raise ValueError(f"Expected one point estimate and 30 bootstrap vectors for {name}")
        yield name, "skin", entry["primary_candidate"], validate_vectors(vector, layer, name), (
            validate_vectors(bootstraps, layer, name)
        )


def read_controls(output, index_hash, method, layers):
    with np.load(output / "permuted_cavs.npz", allow_pickle=False) as archive:
        null_info = json.loads(str(archive["provenance"]))
        null = {layer: validate_vectors(archive[layer], layer, "permuted") for layer in layers}
        if any(array.shape != (null_info["count"], LAYERS[layer]) for layer, array in null.items()):
            raise ValueError("Invalid permutation matrix shape")
    with np.load(output / "background_cavs.npz", allow_pickle=False) as archive:
        background_info = json.loads(str(archive["provenance"]))
        controls = []
        for layer in layers:
            for name in ("background", "matched_skin"):
                vector = validate_vectors(archive[f"{layer}_{name}"], layer, name)
                if vector.ndim != 1:
                    raise ValueError(f"Invalid control CAV dimensions for {layer}/{name}")
                controls.append((f"{layer}/mixed/{method}", name, False, vector, None))
    for info in (null_info, background_info):
        if info["cav_index_sha256"] != index_hash:
            raise ValueError("Controls were fit against a different frozen CAV index")
        if info.get("filter", "frequency") != method:
            raise ValueError(f"Control filter provenance does not match {method}")
    if null_info["activation_cache_sha256_by_id"] != background_info["activation_cache_sha256_by_id"]:
        raise ValueError("Controls were fit against different pilot activation caches")
    return null, controls, null_info, background_info


def permutation_tests(observed, shuffled):
    """Two-sided signed tests around their null centers and an upper-tail magnitude test."""
    null_center = np.array([.5, 0., 0.])
    statistics = np.abs(shuffled - null_center[:, None])
    observed_distance = np.abs(observed - null_center)
    return (1 + (statistics >= observed_distance[:, None]).sum(axis=1)) / (shuffled.shape[1] + 1)


def holm_adjust(p_values):
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    scaled = p_values[order] * np.arange(len(p_values), 0, -1)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(scaled))
    return adjusted


def write_sensitivities(path, rows, logits, evaluations):
    prefix = ["sample_id", "label", "source", "subset", "split", "generator"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*prefix, "fake_logit", "cav", "concept", "sensitivity", "absolute_sensitivity"])
        for name, concept, values in evaluations:
            writer.writerows([*[row[field] for field in prefix], float(logit), name, concept,
                              float(value), abs(float(value))]
                             for row, logit, value in zip(rows, logits, values))


def score(args, samples, rows):
    output = args.output
    gradients, logits, gradient_info = load_gradients(
        output / "gradients.npz", samples, args.manifest, args.weights)
    gradient_hash = digest(output / "gradients.npz")
    index_hash = digest(args.cav_dir / "cav_index.json")
    candidates = list(frozen_directions(args.cav_dir))
    null, controls, null_info, background_info = read_controls(output, index_hash, "frequency", LAYERS)
    null_by_method = {"frequency": null}
    bilateral_output = output / "bilateral"
    bilateral_paths = [bilateral_output / name for name in ("permuted_cavs.npz", "background_cavs.npz")]
    bilateral_info = {}
    if any(path.is_file() for path in bilateral_paths):
        if not all(path.is_file() for path in bilateral_paths):
            raise ValueError("Bilateral control scoring requires both the permutation and background CAVs")
        bilateral_null, bilateral_controls, bilateral_null_info, bilateral_background_info = (
            read_controls(bilateral_output, index_hash, "bilateral", ("layer2",))
        )
        if bilateral_null_info["activation_cache_sha256_by_id"] != null_info["activation_cache_sha256_by_id"]:
            raise ValueError("Bilateral and frequency controls use different pilot activation caches")
        null_by_method["bilateral"] = bilateral_null
        controls.extend(bilateral_controls)
        bilateral_info = {
            "permutation_cavs_sha256": digest(bilateral_paths[0]),
            "background_cavs_sha256": digest(bilateral_paths[1]),
            "permutation_seed": bilateral_null_info["seed"],
            "permutation_count": bilateral_null_info["count"],
            "matched_train_pairs": bilateral_background_info["matched_train_pairs"],
            "significance_scope": "mixed/bilateral, all test, exploratory Holm across 3 layer2 metrics",
        }

    summary, bootstrap_metrics, permutation_metrics, tests, evaluations = [], [], [], [], []
    grouping = groups(rows)
    for name, concept, primary, vector, bootstraps in (*candidates, *controls):
        layer, domain, method = name.split("/")
        gradient = gradients[layer]
        sensitivities = gradient @ vector
        boot_sensitivities = gradient @ bootstraps.T if bootstraps is not None else None
        evaluations.append((name, concept, sensitivities))
        for (group_type, group), ids in grouping.items():
            values = sensitivities[ids]
            observed = summarize(values)
            identifiers = {"layer": layer, "training_domain": domain, "method": method,
                           "concept": concept, "group_type": group_type, "group": group}
            metrics = {**identifiers, "primary_candidate": primary, "n": len(ids),
                       "positive_n": int((values > 0).sum()), "zero_n": int((values == 0).sum()),
                       **dict(zip(METRICS, observed))}
            intervals = {f"{metric}_cav_boot_{end}": "" for metric in METRICS for end in ("lo", "hi")}
            if boot_sensitivities is not None:
                boot_stats = summarize(boot_sensitivities[ids])
                bounds = np.quantile(boot_stats, [.025, .975], axis=1).T
                for metric, (lo, hi) in zip(METRICS, bounds):
                    intervals[f"{metric}_cav_boot_lo"] = lo
                    intervals[f"{metric}_cav_boot_hi"] = hi
                bootstrap_metrics.extend({**identifiers, "bootstrap_id": i,
                                          **dict(zip(METRICS, estimates))}
                                         for i, estimates in enumerate(boot_stats.T, start=1))
            summary.append({**metrics, **intervals})

            null_vectors = null_by_method.get(method, {}).get(layer)
            if concept == "skin" and domain == "mixed" and group_type == "all" and null_vectors is not None:
                shuffled = summarize(gradient @ null_vectors.T)
                permutation_metrics.extend({**identifiers, "permutation_id": i,
                                            **dict(zip(METRICS, estimates))}
                                           for i, estimates in enumerate(shuffled.T, start=1))
                p_values = permutation_tests(observed, shuffled)
                for metric, point, null_values, p_value in zip(METRICS, observed, shuffled, p_values):
                    lo, median, hi = np.quantile(null_values, [.025, .5, .975])
                    tests.append({**identifiers, "metric": metric, "observed": point, "null_median": median,
                                  "null_lo": lo, "null_hi": hi, "n_permutations": len(null_values),
                                  "p_value": p_value})

    for method in null_by_method:
        family = [test for test in tests if test["method"] == method]
        for test, adjusted in zip(family, holm_adjust([test["p_value"] for test in family])):
            test["p_holm"] = adjusted
    write_csv(output / "summary.csv", summary)
    write_csv(output / "cav_bootstrap_metrics.csv", bootstrap_metrics)
    write_csv(output / "permutation_metrics.csv", permutation_metrics)
    write_csv(output / "permutation_tests.csv", tests)
    write_sensitivities(output / "sensitivities.csv", rows, logits, evaluations)
    random_info = write_random_baseline(output, gradients, grouping, gradient_hash)

    info = {
        "evaluation": gradient_info,
        "test_sample_count": len(samples),
        "trained_cav_count": len(candidates),
        "control_cav_count": len(controls),
        "primary_candidate": next(name for name, concept, primary, *_ in candidates if primary),
        "cav_index_sha256": index_hash,
        "gradient_artifact_sha256": gradient_hash,
        "permutation_cavs_sha256": digest(output / "permuted_cavs.npz"),
        "background_cavs_sha256": digest(output / "background_cavs.npz"),
        "scoring_script_sha256": digest(Path(__file__)),
        "cav_bootstrap_percentiles": [.025, .975],
        "cav_bootstrap_scope": "pilot CAV refits; test samples held fixed",
        "permutation_controls": {key: null_info[key] for key in ("seed", "count", "method", "train_pairs")},
        "background_controls": {key: background_info[key]
                                for key in ("method", "train_pairs", "matched_train_pairs", "device")},
        "bilateral_controls": bilateral_info,
        "random_cavs": random_info,
        "significance_scope": "mixed/frequency, all test, Holm across 3 layers and 3 metrics",
        "metrics": {
            "tcav_score": "fraction of samples whose sensitivity is strictly greater than zero",
            "mean_sensitivity": "arithmetic mean of signed directional derivatives",
            "absolute_sensitivity": "arithmetic mean of absolute directional derivatives",
        },
    }
    (output / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {len(candidates)} frozen CAVs, {len(controls)} fitted controls and "
          f"{RANDOM_CAV_COUNT} random directions per layer on {len(samples)} test images")
