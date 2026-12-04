"""Calculate ROC-AUC by manifest comparison group from saved prediction scores."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def calculate(manifest_path, prediction_path, allow_extra_predictions=False):
    manifest_rows = read_rows(manifest_path)
    prediction_rows = read_rows(prediction_path)
    manifest = {row["sample_id"]: row for row in manifest_rows}
    predictions = {row["sample_id"]: row for row in prediction_rows}
    if len(manifest) != len(manifest_rows) or len(predictions) != len(prediction_rows):
        raise ValueError("sample_id 重複")
    if set(manifest) - set(predictions) or (not allow_extra_predictions and set(predictions) - set(manifest)):
        raise ValueError("預測與 manifest 的 sample_id 不一致")
    models = {predictions[sample_id]["model"] for sample_id in manifest}
    if len(models) != 1:
        raise ValueError("每份預測必須只有一個模型")

    groups = defaultdict(list)
    for sample_id, sample in manifest.items():
        prediction = predictions[sample_id]
        for field in ("label", "source", "split", "generator"):
            if sample[field] != prediction[field]:
                raise ValueError(f"{sample_id} 的 {field} 不一致")
        if sample["label"] not in ("0", "1") or not sample["comparison"]:
            raise ValueError(f"{sample_id} 的 label 或 comparison 無效")
        score = float(prediction["score_fake"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{sample_id} 的分數無效")
        groups[sample["comparison"]].append((score, int(sample["label"])))

    result = {}
    for group, values in sorted(groups.items()):
        counts = Counter(label for _, label in values)
        if not counts[0] or not counts[1]:
            raise ValueError(f"{group} 必須同時包含真圖和假圖")
        by_score = defaultdict(lambda: [0, 0])
        for score, label in values:
            by_score[score][label] += 1
        lower_real = twice_wins = 0
        for real, fake in (counts_at_score for _, counts_at_score in sorted(by_score.items())):
            twice_wins += fake * (2 * lower_real + real)
            lower_real += real
        result[group] = {
            "real": counts[0],
            "fake": counts[1],
            "roc_auc": twice_wins / (2 * counts[0] * counts[1]),
        }
    return {
        "model": next(iter(models)),
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "predictions": str(prediction_path),
        "predictions_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        "prediction_rows_used": len(manifest),
        "prediction_rows_total": len(prediction_rows),
        "groups": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--allow-extra-predictions", action="store_true", help="依 manifest 篩選原始預測")
    args = parser.parse_args()
    print(json.dumps(calculate(args.manifest, args.predictions, args.allow_extra_predictions), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
