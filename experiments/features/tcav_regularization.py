"""Tune layer3 frequency CAVs using grouped folds inside pilot training data."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from experiments.features.tcav_compare import OUTPUT, read_rows, write_csv

OUTPUT_DIR = OUTPUT / "regularization"
L2_VALUES = (0.01, 0.1, 1.0, 10.0)
EPOCHS = (10, 30, 100, 300, 800)
SEED = 20261205


def fit(data, train, evaluations, penalty, epochs):
    pairs = data[train][:, [0, 3]]
    raw = np.concatenate((pairs[:, 0], pairs[:, 1]))
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), 1e-4)

    def tensors(indices):
        selected = data[indices][:, [0, 3]]
        features = np.concatenate((selected[:, 0], selected[:, 1]))
        labels = torch.cat((torch.zeros(len(indices)), torch.ones(len(indices))))
        return torch.from_numpy((features - center) / scale), labels

    train_x, train_y = tensors(train)
    eval_tensors = {name: tensors(indices) for name, indices in evaluations.items()}
    weights = torch.nn.Parameter(torch.zeros(train_x.shape[1]))
    intercept = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam((weights, intercept), lr=0.01)
    snapshots = {}
    for epoch in range(1, max(epochs) + 1):
        optimizer.zero_grad()
        bce = F.binary_cross_entropy_with_logits(train_x @ weights + intercept, train_y)
        (bce + 0.5 * penalty * weights.square().sum()).backward()
        optimizer.step()
        if epoch in epochs:
            with torch.no_grad():
                metrics = {}
                for name, (features, labels) in eval_tensors.items():
                    logits = features @ weights + intercept
                    metrics[name + "_bce"] = F.binary_cross_entropy_with_logits(logits, labels).item()
                    metrics[name + "_accuracy"] = ((logits >= 0) == labels.bool()).float().mean().item()
                metrics["train_bce"] = F.binary_cross_entropy_with_logits(train_x @ weights + intercept, train_y).item()
                raw_weights = weights.detach().numpy().copy() / scale
                raw_intercept = intercept.item() - float(raw_weights @ center)
                norm = np.linalg.norm(raw_weights)
                snapshots[epoch] = (metrics, raw_weights / norm, raw_weights, raw_intercept)
    return snapshots


def main():
    torch.set_num_threads(2)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_rows(OUTPUT / "split.csv") if r["eligible"] == "True"]
    data = {}
    for method in ("frequency", "bilateral"):
        values = []
        for row in rows:
            with np.load(OUTPUT / "activations" / (row["sample_id"] + ".npz")) as z:
                values.append(np.stack([z["layer3_original"]] +
                    [z[f"layer3_{method}_{s}"] for s in ("light", "medium", "strong")]))
        data[method] = np.stack(values)
    rng = np.random.default_rng(SEED)
    heldout = np.array([i for i, r in enumerate(rows) if r["split"] == "heldout"])
    records, predictions, results = [], [], {}
    for domain in ("real", "mixed", "fake"):
        train = np.array([i for i, r in enumerate(rows) if r[f"train_{domain}"] == "True"])
        groups = defaultdict(list)
        for index in train:
            groups[rows[index]["group"]].append(index)
        group_list = list(groups.values())
        rng.shuffle(group_list)
        folds = [np.array([i for group in group_list[k::3] for i in group]) for k in range(3)]
        cv_scores = defaultdict(list)
        for fold, validation in enumerate(folds):
            inner_train = np.setdiff1d(train, validation)
            assert set(rows[i]["group"] for i in inner_train).isdisjoint(rows[i]["group"] for i in validation)
            for penalty in L2_VALUES:
                snapshots = fit(data["frequency"], inner_train, {"validation": validation}, penalty, EPOCHS)
                for epoch, (metrics, *_rest) in snapshots.items():
                    cv_scores[penalty, epoch].append(metrics["validation_bce"])
                    records.append({"domain": domain, "fold": fold, "l2": penalty, "epoch": epoch, **metrics})
        best = min(cv_scores, key=lambda key: (np.mean(cv_scores[key]), key[1], -key[0]))
        print(domain, "best", best, "CV BCE", np.mean(cv_scores[best]), flush=True)
        chosen = fit(data["frequency"], train, {"heldout": heldout}, best[0], [best[1]])[best[1]]
        metrics, cav, weights, intercept = chosen
        boot = []
        blocks = list(groups.values())
        for _ in range(12):
            picked = rng.integers(len(blocks), size=len(blocks))
            indices = [i for block in picked for i in blocks[block]]
            boot_cav = fit(data["frequency"], indices, {}, best[0], [best[1]])[best[1]][1]
            boot.append(float(cav @ boot_cav))
        np.savez(OUTPUT_DIR / f"layer3_{domain}_frequency_cav.npz",
                 cav=cav, lr_weights=weights, lr_intercept=intercept)
        projection_summary = {}
        for method, values in data.items():
            delta = (values[heldout] - values[heldout, :1]) @ cav
            projection_summary[method] = {
                "positive": [int((delta[:, j] > 0).sum()) for j in (1, 2, 3)],
                "monotonic": int((np.diff(delta, axis=1) > 0).all(axis=1).sum()),
                "total": len(heldout),
            }
            for i, change in zip(heldout, delta):
                predictions.append({"domain": domain, "method": method, "sample_id": rows[i]["sample_id"],
                                    "subset": rows[i]["subset"],
                                    **{name: float(value) for name, value in zip(("original", "light", "medium", "strong"), change)}})
        results[domain] = {"selected_l2": best[0], "selected_epoch": best[1],
                           "inner_cv_bce": float(np.mean(cv_scores[best])),
                           "train_pairs": len(train), "heldout_pairs": len(heldout),
                           **metrics, "bootstrap_cosines": boot,
                           "bootstrap_cosine_median": float(np.median(boot)),
                           "projection": projection_summary}
    write_csv(OUTPUT_DIR / "inner_cv.csv", records)
    write_csv(OUTPUT_DIR / "heldout_projections.csv", predictions)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    canvas = Image.new("RGB", (1330, 510), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    draw.text((25, 15), "Grouped 3-fold validation BCE | layer3 frequency", fill="black",
              font=ImageFont.load_default(size=22))
    colors = ["#1768b2", "#d55828", "#188353", "#884daa"]
    ceiling = np.ceil(max(r["validation_bce"] for r in records) * 10) / 10
    for index, domain in enumerate(("real", "mixed", "fake")):
        left, top, width, height = 65 + index * 430, 100, 360, 320
        draw.text((left, 65), domain, fill="black", font=font)
        for tick in range(5):
            y = top + tick * height / 4
            draw.line((left, y, left + width, y), fill="#dddddd")
            draw.text((left - 42, y - 8), f"{ceiling * (1-tick/4):.1f}", fill="black", font=font)
        for j, penalty in enumerate(L2_VALUES):
            points = []
            for k, epoch in enumerate(EPOCHS):
                values = [r["validation_bce"] for r in records if r["domain"] == domain and r["l2"] == penalty and r["epoch"] == epoch]
                value = np.mean(values)
                x = left + k * width / 4
                y = top + height * (1 - value / ceiling)
                points.append((x, y))
            draw.line(points, fill=colors[j], width=3)
        for k, epoch in enumerate(EPOCHS):
            draw.text((left + k * width / 4 - 8, top + height + 8), str(epoch), fill="black", font=font)
    for i, penalty in enumerate(L2_VALUES):
        draw.text((55 + i*200, 475), f"L2 = {penalty}", fill=colors[i], font=font)
    canvas.save(OUTPUT_DIR / "grouped_cv.png")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
