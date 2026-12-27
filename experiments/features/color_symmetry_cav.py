"""Fit paired CAVs and evaluate them on the held-out color and symmetry Pilot images."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from experiments.features.color_symmetry_pilot import OUTPUT, SEED, VARIANTS
from experiments.features.color_symmetry_scores import MODELS
from experiments.features.tcav_activations import digest, read_rows
from experiments.features.tcav_compare import bootstrap_indices, write_csv
from experiments.features.tcav_pilot import L2
from experiments.features.tcav_test import save_npz
from experiments.features.tcav_test_report import holm_adjust
from experiments.features.tcav_univfd import fit_direction, pooled_features, pooled_gradients
from models.registry import create_model

LAYERS = {"cnndetection": "layer2", "syntheticsight": "layer3", "univfd": "block17"}
CONCEPTS = {
    "skin_chroma": ("original", "skin_strong", ("original", "skin_light", "skin_strong")),
    "background_chroma": ("original", "background_strong", ("original", "background_light", "background_strong")),
    "symmetry": ("less_symmetric", "more_symmetric", ("less_symmetric", "original", "more_symmetric")),
    "more_vs_original": ("original", "more_symmetric", ("less_symmetric", "original", "more_symmetric")),
    "less_vs_original": ("original", "less_symmetric", ("more_symmetric", "original", "less_symmetric")),
    "warp_control": ("original", "warp_control", ("original", "warp_control")),
}
BOOTSTRAPS = 30
PERMUTATIONS = 299
MAIN_CONCEPTS = ("skin_chroma", "background_chroma", "symmetry")
RANDOM_DIRECTIONS = 199
MAX_FIT_ITERATIONS = 1000


def activate(model, layer, images, differentiate):
    """Hook one layer and optionally differentiate the fake logit at its output."""
    captured = []

    def capture(_module, _inputs, output):
        if differentiate:
            output = output.detach().requires_grad_(True)
        captured.append(output)
        return output

    hook = layer.register_forward_hook(capture)
    try:
        with torch.set_grad_enabled(differentiate):
            inputs = torch.cat([model.preprocess_tensor(image.copy()) for image in images])
            logits = model.forward_logits(inputs)
            activation, = captured
            clip = model.name == "univfd"
            features = pooled_features(activation) if clip else activation.mean(dim=(-2, -1))[:, None]
            gradient_features = None
            if differentiate:
                gradient, = torch.autograd.grad(logits.sum(), activation)
                gradient_features = (pooled_gradients(gradient) if clip
                                     else gradient.sum(dim=(-2, -1))[:, None])
                gradient_features = gradient_features.detach().cpu().numpy()
            return features.detach().cpu().numpy(), logits.detach().cpu().numpy(), gradient_features
    finally:
        hook.remove()


def extract(output, name):
    path = output / "cohort.csv"
    rows = read_rows(path)
    model = create_model(name, weights_path=MODELS[name], device="cpu")
    if name == "univfd":
        layer = model.get_target_layers()["visual.transformer.resblocks.17"]
        representations = ("block17_patch", "block17_cls")
    else:
        layer = getattr(model.model, LAYERS[name])
        model.model.requires_grad_(False)
        representations = (LAYERS[name],)

    all_features, all_logits, all_gradients = [], [], []
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        heldout = [k for k, row in enumerate(batch) if row["split"] == "heldout"]
        images = []
        for row in batch:
            edit_path = output / "edits" / f"{row['sample_id']}.npz"
            if digest(edit_path) != row["edits_sha256"]:
                raise ValueError(f"Pilot edit changed: {edit_path}")
            with np.load(edit_path, allow_pickle=False) as archive:
                if list(archive["variants"]) != list(VARIANTS):
                    raise ValueError(f"Unexpected edit variants: {edit_path}")
                images.append(archive["images"])
        if all(row["split"] == "train" for row in batch):
            # The two light versions are needed only for ordered held-out checks.
            indices = (0, 2, 4, 5, 6, 7)
        else:
            indices = tuple(range(len(VARIANTS)))
        flat = [images[i][variant] for i in range(len(batch)) for variant in indices]
        features, logits = [], []
        for offset in range(0, len(flat), 8):
            f, z, _ = activate(model, layer, flat[offset:offset + 8], differentiate=False)
            features.append(f)
            logits.append(z)
        batch_features = np.concatenate(features)
        batch_logits = np.concatenate(logits)
        shape = (len(batch), len(VARIANTS))
        padded_features = np.full((*shape, *batch_features.shape[1:]), np.nan, dtype=np.float32)
        padded_logits = np.full(shape, np.nan, dtype=np.float32)
        padded_features[:, indices] = batch_features.reshape(len(batch), len(indices), *batch_features.shape[1:])
        padded_logits[:, indices] = batch_logits.reshape(len(batch), len(indices))
        gradients = np.full((len(batch), *batch_features.shape[1:]), np.nan, dtype=np.float32)
        if heldout:
            f, z, gradient = activate(model, layer, [images[i][0] for i in heldout], differentiate=True)
            np.testing.assert_allclose(z, padded_logits[heldout, 0], atol=3e-5, rtol=1e-5)
            np.testing.assert_allclose(f, padded_features[heldout, 0], atol=1e-4, rtol=1e-4)
            gradients[heldout] = gradient
        all_features.append(padded_features)
        all_logits.append(padded_logits)
        all_gradients.append(gradients)
        if start % 20 == 0 or start + len(batch) == len(rows):
            print(f"{name} activations: {start + len(batch)}/{len(rows)}", flush=True)

    logits = np.concatenate(all_logits)
    original = read_rows(Path("results") / f"pilot_{name}" / "predictions.csv")
    previous = {row["sample_id"]: float(row["score_fake"]) for row in original}
    np.testing.assert_allclose(expit(logits[:, 0]), [previous[r["sample_id"]] for r in rows], atol=2e-5, rtol=0)
    save_npz(output / f"{name}.npz", features=np.concatenate(all_features), logits=logits,
             gradients=np.concatenate(all_gradients), sample_ids=[r["sample_id"] for r in rows],
             representations=representations, cohort_sha256=digest(path), weights_id=model.weights_id)


def pair_features(features, variants):
    return features[:, [VARIANTS.index(variant) for variant in variants]]


def control_statistics(pairs, train, group_indices, gradients, rng, observed, permutations):
    """Refit paired label permutations; swap both versions as a whole within each group."""
    group_count = int(group_indices.max()) + 1
    vectors = []
    for mask in rng.integers(0, 2, (permutations, group_count), dtype=bool):
        permuted = pairs[train].copy()
        flip = mask[group_indices]
        permuted[flip] = permuted[flip, ::-1]
        vectors.append(fit_direction(permuted, L2, max_iterations=MAX_FIT_ITERATIONS)[0])
    permuted = gradients @ np.stack(vectors).T
    random = rng.normal(size=(gradients.shape[1], RANDOM_DIRECTIONS))
    random /= np.linalg.norm(random, axis=0)
    random = gradients @ random
    signs = (observed > 0).sum()
    mean = observed.mean()
    null_signs = (permuted > 0).sum(axis=0)
    null_means = permuted.mean(axis=0)
    half = len(observed) / 2
    p_score = (1 + (np.abs(null_signs - half) >= abs(signs - half)).sum()) / (1 + permutations)
    p_mean = (1 + (np.abs(null_means) >= abs(mean)).sum()) / (1 + permutations)
    control = {"permutations": permutations, "score_permutation_p": p_score, "mean_permutation_p": p_mean}
    for label, data in (("random", random), ("permuted", permuted)):
        for metric, values in (("score", (data > 0).mean(axis=0)), ("mean", data.mean(axis=0))):
            low, high = np.quantile(values, [0.025, 0.975])
            control[f"{label}_{metric}_p025"] = low
            control[f"{label}_{metric}_p975"] = high
    return control


def analyze(output):
    path = output / "cohort.csv"
    rows = read_rows(path)
    train = [i for i, row in enumerate(rows) if row["split"] == "train"]
    heldout = [i for i, row in enumerate(rows) if row["split"] == "heldout"]
    _, train_groups = np.unique([rows[i]["group"] for i in train], return_inverse=True)
    take = bootstrap_indices(rows, train, np.random.default_rng(SEED), BOOTSTRAPS)
    summary, projections, comparisons, score_rows = [], [], [], []
    for name in MODELS:
        with np.load(output / f"{name}.npz", allow_pickle=False) as archive:
            if (str(archive["cohort_sha256"]) != digest(path)
                    or list(archive["sample_ids"]) != [r["sample_id"] for r in rows]):
                raise ValueError(f"Invalid cohort cache for {name}")
            features, gradients, logits = archive["features"], archive["gradients"], archive["logits"]
            representations = list(archive["representations"])
        for index in heldout:
            for variant, logit in zip(VARIANTS, logits[index]):
                score_rows.append({"model": name, "sample_id": rows[index]["sample_id"], "variant": variant,
                                   "logit": logit, "delta_logit": logit - logits[index, 0]})
        for rep_index, representation in enumerate(representations):
            fit_all(output, summary, projections, comparisons, rows, train, heldout, train_groups,
                    take, name, representation, features[:, :, rep_index], gradients[heldout, rep_index])

    main_concepts = [row for row in summary if row["concept"] in MAIN_CONCEPTS]
    for metric in ("score", "mean"):
        key = f"{metric}_permutation_p"
        adjusted = holm_adjust([row[key] for row in main_concepts])
        for row in summary:
            row[f"{key}_holm"] = ""
        for row, adjusted_p in zip(main_concepts, adjusted):
            row[f"{key}_holm"] = adjusted_p
    write_csv(output / "cav_summary.csv", summary)
    write_csv(output / "heldout_projections.csv", projections)
    write_csv(output / "direction_controls.csv", comparisons)
    write_csv(output / "heldout_model_logits.csv", score_rows)
    (output / "analysis_info.json").write_text(json.dumps({
        "cohort_sha256": digest(path), "seed": SEED, "l2": L2, "bootstrap_groups": BOOTSTRAPS,
        "main_permutations": PERMUTATIONS, "diagnostic_permutations": 99,
        "random_unit_directions": RANDOM_DIRECTIONS, "representations": LAYERS,
        "max_fit_iterations": MAX_FIT_ITERATIONS,
        "main_concepts": MAIN_CONCEPTS, "holm_within_each_metric": True,
    }, indent=2) + "\n")


def fit_all(output, summary, projections, comparisons, rows, train, heldout, train_groups,
            take, name, representation, features, gradients):
    rng = np.random.default_rng(SEED)
    vectors = {}
    for concept, (negative, positive, ordered) in CONCEPTS.items():
        pairs = pair_features(features, (negative, positive))
        cav, weights, intercept = fit_direction(pairs[train], L2, max_iterations=MAX_FIT_ITERATIONS)
        vectors[concept] = cav
        bootstrap_cavs = np.stack([
            fit_direction(pairs[indices], L2, max_iterations=MAX_FIT_ITERATIONS)[0] for indices in take
        ])
        cosine = bootstrap_cavs @ cav
        projected = (features[heldout] - features[heldout, 0, None]) @ cav
        order = pair_features(projected, ordered)
        derivative = gradients @ cav
        thresholds = (pairs[heldout] @ weights + intercept) > 0
        result = {"model": name, "representation": representation, "concept": concept,
                  "train_count": len(train), "heldout_count": len(heldout),
                  "bootstrap_cosine_median": np.median(cosine), "bootstrap_cosine_p05": np.quantile(cosine, 0.05),
                  "heldout_balanced_accuracy": (np.mean(~thresholds[:, 0]) + np.mean(thresholds[:, 1])) / 2,
                  "heldout_pair_win_rate": np.mean(order[:, -1] > order[:, 0]),
                  "heldout_order": " < ".join(ordered),
                  "heldout_order_rate": np.mean(np.all(np.diff(order, axis=1) > 0, axis=1)),
                  "tcav_positive_fraction": np.mean(derivative > 0), "tcav_mean_derivative": np.mean(derivative)}
        permutations = PERMUTATIONS if concept in MAIN_CONCEPTS else 99
        result.update(control_statistics(pairs, train, train_groups, gradients, rng, derivative, permutations))
        summary.append(result)
        for index, projection, sensitivity in zip(heldout, projected, derivative):
            projections.append({"model": name, "representation": representation, "concept": concept,
                                "sample_id": rows[index]["sample_id"], "subset": rows[index]["subset"],
                                "directional_derivative": sensitivity, **dict(zip(VARIANTS, projection))})
        print(f"Analyzed {name} {representation} {concept}", flush=True)

    save_npz(output / f"directions_{name}_{representation}.npz", **vectors)
    for a, b in (("skin_chroma", "background_chroma"), ("symmetry", "warp_control"),
                 ("more_vs_original", "less_vs_original"), ("more_vs_original", "warp_control"),
                 ("less_vs_original", "warp_control")):
        comparisons.append({"model": name, "representation": representation, "concept": a, "control": b,
                            "cosine": vectors[a] @ vectors[b]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*MODELS, "analyze"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage == "analyze":
        analyze(args.output)
    else:
        extract(args.output, args.stage)


if __name__ == "__main__":
    main()
