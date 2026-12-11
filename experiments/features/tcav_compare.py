"""Compare skin-smoothing CAVs across layers and pilot image domains."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from experiments.features.tcav_activations import LAYERS, OUTPUT, digest, read_rows
from experiments.features.tcav_pilot import EPOCHS, L2, MANIFEST, METHODS, SEED, STRENGTHS

LEGACY_SPLIT = Path("results/tcav_layer3_pilot/split.csv")
DOMAINS = ("real", "fake", "mixed")
SUBSETS = {
    "real": ("ffhq", "wiki"),
    "fake": ("stylegan", "text2img", "inpainting"),
}
BOOTSTRAPS = 12


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cluster(rows):
    """Group on identity, DFF pair ID and pHash Hamming distance <= 4."""
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    hashes = [int(row["phash"], 16) for row in rows]
    for index, row in enumerate(rows):
        for previous in range(index):
            other = rows[previous]
            match = any(row[key] and row[key] == other[key] for key in ("identity_key", "pair_id"))
            if match or (hashes[index] ^ hashes[previous]).bit_count() <= 4:
                parents[root(index)] = root(previous)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[root(index)].append(row)
    return list(groups.values())


def assign_splits(rows, legacy, rng):
    groups = cluster(rows)
    targets = {subset: round(.2 * count) for subset, count in
               Counter(row["subset"] for row in rows if row["eligible"]).items()}
    split_rows = []
    candidate_groups = []
    holdout = Counter()
    for group in groups:
        legacy_splits = {legacy[row["sample_id"]] for row in group if row["sample_id"] in legacy}
        if len(legacy_splits) > 1:
            raise ValueError("Legacy train and holdout intersect in a pilot identity cluster")
        group_id = group[0]["sample_id"]
        for row in group:
            row["group"] = group_id
        if not legacy_splits:
            candidate_groups.append(group)
            continue
        split = legacy_splits.pop()
        if split == "heldout":
            holdout.update(row["subset"] for row in group if row["eligible"])
        for row in group:
            row["split"] = split
        split_rows.extend(group)

    for index in rng.permutation(len(candidate_groups)):
        group = candidate_groups[index]
        sizes = Counter(row["subset"] for row in group if row["eligible"])
        gain = sum(abs(targets[subset] - holdout[subset]) -
                   abs(targets[subset] - holdout[subset] - count)
                   for subset, count in sizes.items())
        split = "heldout" if gain > 0 else "train"
        if gain > 0:
            holdout.update(sizes)
        for row in group:
            row["split"] = split
        split_rows.extend(group)
    return sorted(split_rows, key=lambda row: row["sample_id"])


def legacy_real_splits(rows):
    real = [row for row in rows if row["eligible"] and row["label"] == "0"]
    groups = cluster(real)
    np.random.default_rng(SEED).shuffle(groups)
    splits = {}
    heldout_count = 0
    for group in groups:
        heldout = heldout_count < round(.2 * len(real))
        if heldout:
            heldout_count += len(group)
        splits.update((row["sample_id"], "heldout" if heldout else "train") for row in group)
    return splits


def select_training(rows, rng):
    by_subset = defaultdict(list)
    for index, row in enumerate(rows):
        if row["split"] == "train":
            by_subset[row["subset"]].append(index)
    selections = {domain: sorted(index for subset in subsets for index in by_subset[subset])
                  for domain, subsets in SUBSETS.items()}
    # A domain total divisible by 2 and 3 permits equal counts per subset in each domain.
    count = min(len(by_subset[subset]) * len(subsets)
                for subsets in SUBSETS.values() for subset in subsets)
    count -= count % 6
    if count == 0:
        raise ValueError("Insufficient eligible pilot training data for mixed CAVs")
    selections["mixed"] = sorted(
        index for subsets in SUBSETS.values() for subset in subsets
        for index in rng.choice(by_subset[subset], count // len(subsets), replace=False)
    )
    return selections


def bootstrap_indices(rows, indices, rng, count=BOOTSTRAPS):
    blocks = defaultdict(list)
    for index in indices:
        blocks[rows[index]["group"]].append(index)
    blocks = list(blocks.values())
    return [[index for block in rng.integers(len(blocks), size=len(blocks))
             for index in blocks[block]] for _ in range(count)]


def fit(data, indices, holdouts=None, l2=L2, epochs=EPOCHS):
    """Fit the original layer3 LR recipe and record holdout BCE at matching epochs."""
    pairs = data[indices][:, [0, 3]]
    raw = np.concatenate([pairs[:, 0], pairs[:, 1]])
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), 1e-4)

    def tensors(samples):
        features = np.concatenate([samples[:, 0], samples[:, 1]])
        labels = torch.cat((torch.zeros(len(samples)), torch.ones(len(samples))))
        return torch.from_numpy((features - center) / scale), labels

    features, labels = tensors(pairs)
    validation = {name: tensors(data[ids][:, [0, 3]]) for name, ids in (holdouts or {}).items()}
    weights = torch.nn.Parameter(torch.zeros(features.shape[1]))
    intercept = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam([weights, intercept], lr=.01)
    history = []
    for epoch in range(epochs + 1):
        optimizer.zero_grad()
        bce = F.binary_cross_entropy_with_logits(features @ weights + intercept, labels)
        objective = bce + .5 * l2 * weights.square().sum()
        if validation and epoch % 10 == 0:
            with torch.no_grad():
                losses = {name: F.binary_cross_entropy_with_logits(x @ weights + intercept, y).item()
                          for name, (x, y) in validation.items()}
            history.append({"epoch": epoch, "train_bce": bce.item(),
                            "train_objective": objective.item(), **losses})
        if epoch < epochs:
            objective.backward()
            optimizer.step()
    raw_weights = weights.detach().numpy() / scale
    raw_intercept = intercept.item() - float(raw_weights @ center)
    norm = np.linalg.norm(raw_weights)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("CAV weights have invalid norm")
    return raw_weights / norm, raw_weights, raw_intercept, history


def projection_metrics(changes):
    levels = STRENGTHS[1:]
    return {
        "pairs": len(changes),
        "positive_counts": dict(zip(levels, map(int, (changes[:, 1:] > 0).sum(axis=0)))),
        "median_delta": dict(zip(levels, map(float, np.median(changes[:, 1:], axis=0)))),
        "monotonic_count": int((np.diff(changes, axis=1) > 0).all(axis=1).sum()),
    }


def plot_loss(output, histories):
    canvas = Image.new("RGB", (1320, 1040), "white")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=24)
    font = ImageFont.load_default(size=16)
    draw.text((30, 12), "Original vs. strong smoothing | binary cross-entropy", fill="black", font=title)
    draw.text((32, 46), "Blue: train    Orange: all held out    Green: real held out    Purple: fake held out",
              fill="#333333", font=font)
    lines = (("train_bce", "#1768b2"), ("heldout_real_bce", "#267e52"),
             ("heldout_fake_bce", "#812da0"), ("heldout_bce", "#d55828"))
    epochs = max(item["epoch"] for history in histories.values() for item in history)
    top_loss = max(item[field] for history in histories.values() for item in history for field, _ in lines)
    ceiling = np.ceil(max(.7, top_loss) * 10) / 10
    for index, ((domain, method), history) in enumerate(histories.items()):
        x = 50 + (index % 2) * 655
        y = 84 + (index // 2) * 315
        height, width = 238, 550
        draw.text((x, y), f"{domain} | {method}", fill="black", font=font)
        y += 30
        for tick in range(5):
            grid_y = y + height * tick / 4
            draw.line((x, grid_y, x + width, grid_y), fill="#dddddd", width=1)
            draw.text((x - 45, grid_y - 8), f"{ceiling * (1 - tick / 4):.2f}", fill="black", font=font)
        for epoch in np.linspace(0, epochs, 5, dtype=int):
            draw.text((x + width * epoch / epochs - 6, y + height + 7),
                      str(epoch), fill="black", font=font)
        for field, color in lines:
            points = [(x + width * item["epoch"] / epochs, y + height * (1 - item[field] / ceiling))
                      for item in history]
            draw.line(points, fill=color, width=3)
    canvas.save(output)


def plot_stability(output, runs):
    height = 131 + len(runs) * 47
    canvas = Image.new("RGB", (1050, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    draw.text((25, 15), "Bootstrap cosine similarity to the full training CAV",
              fill="black", font=ImageFont.load_default(size=23))
    draw.text((25, 52), "Blue: bilateral    Orange: frequency    Diamond: median",
              fill="#333333", font=font)
    left, right = 245, 1010
    for tick in range(5):
        value = -1 + tick / 2
        x = left + (right - left) * tick / 4
        draw.line((x, 82, x, height - 45), fill="#dddddd")
        draw.text((x - 13, height - 40), f"{value:.1f}", fill="black", font=font)
    for index, (name, stats) in enumerate(runs.items()):
        y = 100 + index * 47
        color = "#1768b2" if name.endswith("bilateral") else "#d55828"
        draw.text((25, y - 8), name.replace("/", " | "), fill="black", font=font)
        for j, value in enumerate(stats["bootstrap_cosines"]):
            x = left + (right - left) * (value + 1) / 2
            cy = y + (j % 3 - 1) * 8
            draw.ellipse((x - 3, cy - 3, x + 3, cy + 3), fill=color)
        x = left + (right - left) * (stats["bootstrap_median"] + 1) / 2
        draw.polygon([(x, y - 7), (x + 7, y), (x, y + 7), (x - 7, y)], outline="#15222d", width=2)
    canvas.save(output)


def plot_projections(output, runs):
    canvas = Image.new("RGB", (1160, 190 + len(runs) * 40), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    draw.text((25, 15), "Held-out projection checks | fraction of images",
              fill="black", font=ImageFont.load_default(size=23))
    draw.text((25, 49), "Light, medium and strong must exceed original. Ordered checks all four levels.",
              fill="#333333", font=font)
    for block, label in enumerate(("Same smoothing method", "Other smoothing method")):
        left = 292 + block * 416
        draw.text((left, 85), label, fill="black", font=font)
        for column, level in enumerate(("Light", "Medium", "Strong", "Ordered")):
            draw.text((left + column * 100, 115), level, fill="black", font=font)
    for row, (name, stats) in enumerate(runs.items()):
        y = 147 + row * 40
        method = name.rsplit("/", 1)[-1]
        other = next(candidate for candidate in METHODS if candidate != method)
        draw.text((25, y + 5), name.replace("/", " | "), fill="black", font=font)
        for block, evaluation in enumerate((method, other)):
            record = stats["projections"][evaluation]["all"]
            counts = [*record["positive_counts"].values(), record["monotonic_count"]]
            for column, count in enumerate(counts):
                fraction = count / record["pairs"]
                x = 292 + block * 416 + column * 100
                draw.rectangle((x, y, x + 88, y + 30), fill="#ebf0f5")
                if count:
                    draw.rectangle((x, y, x + round(88 * fraction), y + 30), fill="#bdd9ef")
                draw.text((x + 13, y + 4), f"{fraction:.1%}", fill="black", font=font)
    canvas.save(output)


def analyze(output, legacy_path, l2=L2, epochs=EPOCHS, bootstraps=BOOTSTRAPS):
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    inputs = json.loads((output / "extraction_inputs.json").read_text())
    layers = inputs.get("layers", LAYERS)
    if inputs["files"][str(MANIFEST)] != digest(MANIFEST):
        raise ValueError("Current pilot manifest does not match activation provenance")
    rows = []
    vectors = {layer: {method: [] for method in METHODS} for layer in layers}
    for row in read_rows(MANIFEST):
        sample = row["sample_id"]
        rows.append({key: row[key] for key in ("sample_id", "source", "subset", "label",
                                              "identity_key", "pair_id", "phash")})
        with np.load(output / "activations" / f"{sample}.npz") as record:
            rows[-1]["eligible"] = "failure" not in record
            rows[-1]["failure"] = "" if rows[-1]["eligible"] else str(record["failure"].item())
            if rows[-1]["eligible"]:
                for layer in layers:
                    for method in METHODS:
                        names = [f"{layer}_original"] + [f"{layer}_{method}_{s}" for s in STRENGTHS[1:]]
                        vectors[layer][method].append(np.stack([record[name] for name in names]))
    positions = {row["sample_id"]: index for index, row in
                 enumerate(row for row in rows if row["eligible"])}
    legacy = legacy_real_splits(rows)
    if legacy_path is not None:
        prior = {row["sample_id"]: row["split"] for row in read_rows(legacy_path)}
        if prior != legacy:
            raise ValueError("The current eligible real samples do not reproduce the original split")
    rows = assign_splits(rows, legacy, rng)
    eligible = [row for row in rows if row["eligible"]]
    order = [positions[row["sample_id"]] for row in eligible]
    heldout = [i for i, row in enumerate(eligible) if row["split"] == "heldout"]
    selections = select_training(eligible, rng)
    boots = {key: bootstrap_indices(eligible, value, rng, bootstraps) for key, value in selections.items()}
    resamples = {key: [[eligible[index]["sample_id"] for index in draw] for draw in draws]
                 for key, draws in boots.items()}
    (output / "bootstrap_samples.json").write_text(json.dumps(resamples, indent=2) + "\n")
    selected = {key: {eligible[i]["sample_id"] for i in value} for key, value in selections.items()}
    for row in rows:
        for key in DOMAINS:
            row[f"train_{key}"] = row["sample_id"] in selected[key]
    write_csv(output / "split.csv", rows)

    holdout_groups = {"all": np.arange(len(heldout))}
    for subset in ("ffhq", "wiki", "stylegan", "text2img", "inpainting", "real", "fake"):
        holdout_groups[subset] = np.array([
            j for j, i in enumerate(heldout) if subset == eligible[i]["subset"] or
            subset == ("real" if eligible[i]["label"] == "0" else "fake")
        ], dtype=int)
    heldout_indices = np.asarray(heldout)
    loss_holdouts = {"heldout_bce": heldout_indices,
                     "heldout_real_bce": heldout_indices[holdout_groups["real"]],
                     "heldout_fake_bce": heldout_indices[holdout_groups["fake"]]}
    report = {
        "pilot_input": len(rows), "eligible": len(eligible), "seed": SEED,
        "manifest_sha256": inputs["files"][str(MANIFEST)],
        "audit_sha256": inputs["audit_sha256"], "excluded_ids_checked": inputs["excluded_ids_checked"],
        "weights_sha256": inputs["files"]["weights/blur_jpg_prob0.5.pth"],
        "legacy_split_sha256": digest(legacy_path) if legacy_path is not None else None,
        "layer_dimensions": layers, "epochs": epochs, "l2": l2, "bootstrap_runs": bootstraps,
        "optimizer": "Adam", "learning_rate": .01,
        "scaling": "training-only per-channel mean/std, std floor 1e-4",
        "activation_inputs_sha256": digest(output / "extraction_inputs.json"),
        "bootstrap_samples_sha256": digest(output / "bootstrap_samples.json"),
        "analysis_script_sha256": digest(Path(__file__)),
        "smoothing_parameters": {key: inputs[key] for key in ("filters", "blend", "feather_pixels")},
        "eligible_by_subset": dict(Counter(row["subset"] for row in eligible)),
        "failures": dict(Counter(row["failure"] for row in rows if not row["eligible"])),
        "training_counts": {key: dict(Counter(eligible[i]["subset"] for i in value))
                            for key, value in selections.items()},
        "heldout_counts": {group: len(indices) for group, indices in holdout_groups.items()},
        "runs": {}, "between_training_domains_cosine": {}, "between_smoothing_methods_cosine": {},
    }
    all_projections = []
    all_history = []
    for layer, method_vectors in vectors.items():
        data = {method: np.stack(arrays)[order] for method, arrays in method_vectors.items()}
        curves = {}
        fitted = defaultdict(dict)
        for domain, indices in selections.items():
            for method, values in data.items():
                name = f"{layer}/{domain}/{method}"
                print(f"Fitting {name} on {len(indices)} pairs", flush=True)
                cav, weights, intercept, history = fit(values, indices, loss_holdouts, l2, epochs)
                fitted[method][domain] = cav
                cosine = []
                weights_boot = []
                for draw in boots[domain]:
                    boot_cav, _, _, _ = fit(values, draw, l2=l2, epochs=epochs)
                    cosine.append(float(boot_cav @ cav))
                    weights_boot.append(boot_cav)
                bootstrap = np.stack(weights_boot)
                pairwise = bootstrap @ bootstrap.T
                pairwise_values = pairwise[np.triu_indices(bootstraps, k=1)]
                np.savez(output / f"{name.replace('/', '_')}_cav.npz", cav=cav,
                         lr_weights=weights, lr_intercept=intercept, bootstrap_cavs=bootstrap)
                logits = values[heldout][:, [0, 3]] @ weights + intercept
                correct = (logits >= 0) == np.array([False, True])
                stats = {
                    "train_pairs": len(indices), "final_losses": history[-1],
                    "bootstrap_cosines": cosine, "bootstrap_median": float(np.median(cosine)),
                    "bootstrap_pairwise_cosine_median": float(np.median(pairwise_values)) if len(pairwise_values) else None,
                    "bootstrap_pairwise_cosine_min": float(pairwise_values.min()) if len(pairwise_values) else None,
                    "heldout_accuracy": {key: float(correct[ids].mean()) for key, ids in holdout_groups.items()},
                    "projections": {},
                }
                for eval_method, eval_values in data.items():
                    deltas = eval_values[heldout] - eval_values[heldout, :1]
                    changes = deltas @ cav
                    boot_changes = deltas @ bootstrap.T
                    stats["projections"][eval_method] = {
                        key: {**projection_metrics(changes[ids]),
                              "bootstrap_monotonic_fractions": list(map(float,
                                  (np.diff(boot_changes[ids], axis=1) > 0).all(axis=1).mean(axis=0)))}
                        for key, ids in holdout_groups.items()
                    }
                    for i, delta in zip(heldout, changes):
                        row = eligible[i]
                        all_projections.append({
                            "layer": layer, "training_domain": domain, "training_method": method,
                            "evaluation_method": eval_method, "sample_id": row["sample_id"],
                            "subset": row["subset"], "label": row["label"],
                            **{f"{level}_delta": float(value) for level, value in zip(STRENGTHS, delta)},
                        })
                curves[domain, method] = history
                all_history.extend({"layer": layer, "domain": domain, "method": method, **item}
                                   for item in history)
                report["runs"][name] = stats
        report["between_training_domains_cosine"][layer] = {
            method: {f"{first}_vs_{second}": float(cavs[first] @ cavs[second])
                     for first, second in (("real", "fake"), ("real", "mixed"), ("fake", "mixed"))}
            for method, cavs in fitted.items()
        }
        report["between_smoothing_methods_cosine"][layer] = {
            domain: float(fitted["bilateral"][domain] @ fitted["frequency"][domain])
            for domain in DOMAINS
        }
        plot_loss(output / f"{layer}_loss.png", curves)

    write_csv(output / "loss.csv", all_history)
    write_csv(output / "heldout_projections.csv", all_projections)
    plot_stability(output / "bootstrap_cosines.png", report["runs"])
    plot_projections(output / "projection_checks.png", report["runs"])
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {len(report['runs'])} CAVs and diagnostics to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--legacy-split", type=Path,
                        default=LEGACY_SPLIT if LEGACY_SPLIT.exists() else None,
                        help="optional archived layer3 split to verify against the rebuilt split")
    parser.add_argument("--l2", type=float, default=L2)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--bootstraps", type=int, default=BOOTSTRAPS)
    args = parser.parse_args()
    if args.l2 < 0 or args.epochs < 1 or args.bootstraps < 1:
        parser.error("l2 must be nonnegative, epochs and bootstraps must be positive")
    analyze(args.output, args.legacy_split, args.l2, args.epochs, args.bootstraps)


if __name__ == "__main__":
    main()
