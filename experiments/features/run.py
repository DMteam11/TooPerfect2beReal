"""Compute facial features once per sample and optionally render an ROI demo."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from data.manifest import Sample, load_manifest, load_rgb_image
from models.base import FaceDetector


DEFAULT_REFERENCE = Path(__file__).resolve().parents[2] / "data" / "pilot_manifest.csv"


def _show_progress(stage: str, index: int, total: int, start: float, last: float) -> float:
    now = time.monotonic()
    if index in (1, total) or index % 25 == 0 or now - last >= 10:
        elapsed = now - start
        remaining = elapsed / index * (total - index)
        print(f"{stage} {index}/{total} ({index / total:.1%}) | 預估剩餘 {remaining:.0f} 秒", flush=True)
        return now
    return last


def run_skin_features(
    samples: list[Sample],
    output_dir: Path,
    *,
    roi_config: Path | None = None,
    reference_manifest: Path = DEFAULT_REFERENCE,
    reference_split: str = "pilot",
    manifest: Path | None = None,
    demo: bool = False,
) -> None:
    import face_alignment
    import torch

    from experiments.occlusion.roi import CONFIG_PATH, detect_face, load_config
    from experiments.features.face_geometry import (
        GEOMETRY_FIELDS,
        PROPORTION_NAMES,
        ProportionReference,
        facial_ratios,
        measure_geometry,
    )
    from experiments.features.face_skin import MODEL_SHA256, FaceSkinSegmenter
    from experiments.features.skin import (
        METRIC_FIELDS,
        MIN_FOREHEAD_FRACTION,
        MIN_FOREHEAD_PIXELS,
        SKIN_QA_FIELDS,
        compute_skin_roi,
        measure_skin,
    )

    if not samples:
        raise ValueError("沒有符合條件的樣本")
    if reference_split == "test":
        raise ValueError("比例參考資料請使用 pilot 或其他開發切分")
    config_path = roi_config or CONFIG_PATH
    config = load_config(config_path)
    segmenter = FaceSkinSegmenter()

    target_ids = {sample.sample_id for sample in samples}
    target_paths = {sample.path.resolve() for sample in samples}
    reference_samples = [
        sample for sample in load_manifest(reference_manifest, reference_split)
        if sample.label == 0 and sample.sample_id not in target_ids and sample.path not in target_paths
    ]
    reference_ratios = []
    start = last = time.monotonic()
    for index, sample in enumerate(reference_samples, start=1):
        landmarks, _, _, _ = detect_face(load_rgb_image(sample.path), config)
        if landmarks is not None:
            ratios = facial_ratios(landmarks)
            if ratios is not None:
                reference_ratios.append(ratios)
        last = _show_progress("比例參考", index, len(reference_samples), start, last)
    reference = ProportionReference.fit(reference_ratios)

    rows = []
    tiles = []
    start = last = time.monotonic()
    for index, sample in enumerate(samples, start=1):
        rgb = load_rgb_image(sample.path)
        roi = compute_skin_roi(rgb, sample.sample_id, config)
        facial_skin = segmenter.visible_skin(rgb) if not roi.roi_failed else None
        metrics, forehead = measure_skin(rgb, roi, facial_skin)
        face = ~roi.masks["background"] if not roi.roi_failed else None
        geometry = measure_geometry(rgb, roi.landmarks, face, reference)
        rows.append({
            "sample_id": sample.sample_id,
            "roi_failed": roi.roi_failed,
            "roi_failure_reason": roi.failure_reason,
            **geometry,
            **metrics,
        })
        if demo and index <= 25:
            from experiments.features.demo import render_tile

            tiles.append(render_tile(rgb, roi, forehead, metrics))
        last = _show_progress("逐圖特徵", index, len(samples), start, last)

    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "roi_failed", "roi_failure_reason", *GEOMETRY_FIELDS, *METRIC_FIELDS, *SKIN_QA_FIELDS]
    csv_path = output_dir / "features.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "feature_definition": "face_features_v1",
        "roi_version": config["version"],
        "roi_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "face_alignment_version": face_alignment.__version__,
        "litert_version": version("ai-edge-litert"),
        "skin_model_sha256": MODEL_SHA256,
        "min_forehead_valid_pixels": MIN_FOREHEAD_PIXELS,
        "min_forehead_fraction_of_candidate_interior": MIN_FOREHEAD_FRACTION,
        "torch_version": torch.__version__,
        "device": config["landmarks"]["device"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(rows),
        "roi_failed": sum(row["roi_failed"] for row in rows),
        "proportion_reference": {
            "manifest": reference_manifest.name,
            "manifest_sha256": hashlib.sha256(reference_manifest.read_bytes()).hexdigest(),
            "split": reference_split,
            "sample_count": len(reference_ratios),
            "ratio_names": PROPORTION_NAMES,
            "mean": reference.mean.tolist(),
            "covariance": (reference.factor @ reference.factor.T).tolist(),
        },
        "missing_metrics": {
            field: sum(row[field] is None for row in rows) for field in GEOMETRY_FIELDS + METRIC_FIELDS
        },
    }
    if manifest is not None:
        metadata["manifest"] = manifest.name
        metadata["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    (output_dir / "skin_run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if demo:
        from experiments.features.demo import save_grid

        save_grid(tiles, output_dir / "skin_roi_demo.png")
    print(f"已寫出 {len(rows)} 筆特徵至 {csv_path}", flush=True)


def run(model: FaceDetector, samples: list[Sample], output_dir: Path) -> None:
    run_skin_features(samples, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="逐圖計算對稱度、比例典型性與皮膚特徵")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split")
    parser.add_argument("--roi-config", type=Path)
    parser.add_argument("--reference-manifest", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--reference-split", default="pilot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-prefix", help="只選取 sample_id 以此字串開頭的圖片")
    parser.add_argument("--limit", type=int, help="最多處理的圖片數")
    parser.add_argument("--demo", action="store_true", help="將前 25 個樣本繪成原圖與遮罩並排圖")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必須大於 0")
    samples = load_manifest(args.manifest, args.split, require_generator=True)
    if args.sample_prefix:
        samples = [sample for sample in samples if sample.sample_id.startswith(args.sample_prefix)]
    run_skin_features(
        samples[:args.limit],
        args.out,
        roi_config=args.roi_config,
        reference_manifest=args.reference_manifest,
        reference_split=args.reference_split,
        manifest=args.manifest,
        demo=args.demo,
    )


if __name__ == "__main__":
    main()
