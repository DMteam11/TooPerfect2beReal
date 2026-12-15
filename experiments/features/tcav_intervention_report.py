"""Summarize paired skin and background image interventions."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from experiments.features.tcav_activations import digest, read_rows
from experiments.features.tcav_intervention import MANIFEST, OUT
from experiments.features.tcav_compare import write_csv


def main():
    rows = read_rows(OUT / "per_image.csv")
    manifest = read_rows(MANIFEST)
    grouped = {}
    for row in rows:
        grouped.setdefault(row["sample_id"], []).append(row)
    if set(grouped) != {r["sample_id"] for r in manifest}:
        raise ValueError("Intervention output is incomplete or does not match the test manifest")
    for sample_id, entries in grouped.items():
        expected = {(m, r) for m in ("frequency", "bilateral") for r in ("skin", "background")}
        actual = {(r["method"], r["region"]) for r in entries}
        if entries[0]["status"] == "ok" and (len(entries) != 4 or actual != expected):
            raise ValueError(f"Incomplete intervention conditions for {sample_id}")
        if entries[0]["status"] != "ok" and len(entries) != 1:
            raise ValueError(f"Invalid failed sample record for {sample_id}")
    successful = [r for r in rows if r["status"] == "ok"]
    results = []
    for method in ("frequency", "bilateral"):
        for region in ("skin", "background"):
            for kind, value in (("all", "all"), ("label", "0"), ("label", "1"),
                                *(("subset", v) for v in sorted({r["subset"] for r in manifest}))):
                selected = [r for r in successful if r["method"] == method and r["region"] == region
                            and (kind == "all" or r[kind] == value)]
                d = np.array([float(r["delta_logit"]) for r in selected])
                ratios = np.array([float(r["laplacian_ratio"]) for r in selected if r["laplacian_ratio"]])
                probs = np.array([expit(float(r["edited_logit"]))-expit(float(r["original_logit"]))
                                  for r in selected])
                results.append({"method": method, "region": region, "group_type": kind, "group": value,
                                "n": len(d), "positive_logit_fraction": float((d > 0).mean()),
                                "mean_delta_logit": float(d.mean()), "median_delta_logit": float(np.median(d)),
                                "mean_abs_delta_logit": float(abs(d).mean()),
                                "mean_delta_probability": float(probs.mean()),
                                "laplacian_n": len(ratios), "laplacian_decreased_fraction": float((ratios < 1).mean()),
                                "median_laplacian_ratio": float(np.median(ratios)),
                                "spearman_laplacian_delta_logit": float(spearmanr(
                                    [float(r["laplacian_edited"])-float(r["laplacian_original"]) for r in selected],
                                    d).statistic)})
    write_csv(OUT / "summary.csv", results)
    paired = []
    for method in ("frequency", "bilateral"):
        for sample_id, entries in grouped.items():
            if entries[0]["status"] != "ok":
                continue
            skin = next(r for r in entries if r["method"] == method and r["region"] == "skin")
            bg = next(r for r in entries if r["method"] == method and r["region"] == "background")
            paired.append({"sample_id":sample_id, "label":skin["label"], "subset":skin["subset"],
                           "method":method, "skin_delta_logit":float(skin["delta_logit"]),
                           "background_delta_logit":float(bg["delta_logit"]),
                           "skin_minus_background":float(skin["delta_logit"])-float(bg["delta_logit"])})
    write_csv(OUT / "paired.csv", paired)
    info = {"manifest_sha256": digest(MANIFEST), "per_image_sha256": digest(OUT / "per_image.csv"),
            "test_n":len(manifest), "included":len(successful)//4,
            "failures":dict(Counter(entries[0]["status"] for entries in grouped.values()
                                    if entries[0]["status"] != "ok")),
            "unit": "image", "note": "descriptive; samples may share identities or source pairs"}
    (OUT/"summary_info.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
