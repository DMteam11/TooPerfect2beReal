"""遮擋與平滑實驗的執行。由專案根目錄的 run.py 呼叫，一次跑一個模型。

- 遮擋：9 個區域 × 4 種填法，並與同形狀的隨機位置比較（任意、臉內、臉外）。
- 平滑：皮膚（實驗組）與背景（對照組），兩種濾波。
要跑的項目全部列在 perturb_v2.json。`occlusion` 跑全部遮擋與 strong 平滑，`occlusion_strength` 跑 light、medium 平滑。

輸出 perturbations.csv 的欄位依 INTERFACE_CONTRACT.md 第 5 節，每列為 (sample, perturbation, threshold)。
ROI 失敗、區域無效或對照放不下時，該列保留但分數欄留空。
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from data.manifest import Sample, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.skin import SkinROI, compute_skin_roi
from experiments.occlusion.perturb import OCCLUDE, blur_image, occlude, smooth_edit
from experiments.occlusion.regions import build_regions, control_seed, face_area, place_masks, smoothing_weights
from experiments.occlusion.roi import load_config
from models.base import FaceDetector

PERTURB_CONFIG = Path(__file__).with_name("perturb_v2.json")
PILOT_THRESHOLDS = (Path(__file__).resolve().parents[2] / "docs" / "validation" / "formal_results"
                    / "pilot_thresholds_youden.json")
FIELDS = [
    "sample_id", "model", "perturbation_id", "region", "method", "strength", "seed",
    "roi_failed", "score_original", "score_modified", "delta_score",
    "threshold_id", "threshold", "label_flipped",
]


@dataclass(frozen=True)
class Planned:
    """一項擾動。遮擋的 strength 為填法代號。"""
    region: str
    kind: str
    method: str
    strength: str

    @property
    def perturbation_id(self) -> str:
        return f"{self.region}|{self.kind}|{self.method}|{self.strength}"


def load_perturb_config(path: Path = PERTURB_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def occlusion_plan(cfg: dict) -> list[Planned]:
    return [Planned(region, kind, OCCLUDE, fill) for region, kinds in cfg["occlude"]["region_kinds"].items()
            for kind in kinds for fill in cfg["occlude"]["fills"]]


def smoothing_plan(cfg: dict, strengths: list[str]) -> list[Planned]:
    return [Planned(region, kind, method, strength) for method in cfg["smooth"]["methods"]
            for strength in strengths for region, kind in (("skin", "real"), ("background", "ctl"))]


def build_sources(rgb: np.ndarray, roi: SkinROI, visible: np.ndarray, sample_id: str, planned: list[Planned],
                  roi_cfg: dict, cfg: dict) -> dict[Planned, np.ndarray]:
    """每項擾動要用的輸入：遮擋為布林遮罩，平滑為羽化權重。無法產生的項目不列入。"""
    regions = build_regions(rgb, roi, visible, roi_cfg)
    masks: dict = {}
    if any(p.method == OCCLUDE for p in planned):
        masks = place_masks(regions, face_area(roi), sample_id, roi_cfg, cfg["occlude"]["region_kinds"])
    weights = smoothing_weights(regions, cfg["smooth"]["min_weight_pixels"])
    alphas = {} if weights is None else dict(zip((("skin", "real"), ("background", "ctl")), weights))
    sources = {}
    for p in planned:
        source = (masks if p.method == OCCLUDE else alphas).get((p.region, p.kind))
        if source is not None:
            sources[p] = source
    return sources


def threshold_table(model: FaceDetector, threshold_ids) -> dict[str, float]:
    table: dict[str, float] = {}
    for tid in threshold_ids:
        if tid == "official":
            table[tid] = float(model.threshold)
        elif tid == "pilot_youden":
            payload = json.loads(PILOT_THRESHOLDS.read_text(encoding="utf-8"))
            table[tid] = float(payload["models"][model.name]["candidate_threshold"])
        else:
            raise ValueError(f"未知的 threshold_id {tid!r}")
    return table


def sample_rows(sample_id: str, model_name: str, planned: list[Planned], sources: dict[Planned, np.ndarray],
                rgb: np.ndarray | None, score: Callable[[np.ndarray], float],
                thresholds: dict[str, float]) -> list[dict]:
    """一張圖的所有列。rgb 為 None 代表 ROI 失敗。"""
    original = None if rgb is None else float(score(rgb))
    blurred = None if rgb is None else blur_image(rgb)
    rows: list[dict] = []
    for p in planned:
        modified = None
        if original is not None and p in sources:
            image = (occlude(rgb, sources[p], p.strength, blurred) if p.method == OCCLUDE
                     else smooth_edit(rgb, sources[p], p.method, p.strength))
            modified = float(score(image))
        is_random = p.method == OCCLUDE and p.kind != "real"
        for tid, threshold in thresholds.items():
            rows.append({
                "sample_id": sample_id,
                "model": model_name,
                "perturbation_id": p.perturbation_id,
                "region": p.region,
                "method": p.method,
                "strength": p.strength,
                "seed": control_seed(sample_id, p.region, p.kind) if is_random else "",
                "roi_failed": int(rgb is None),
                "score_original": "" if original is None else original,
                "score_modified": "" if modified is None else modified,
                "delta_score": "" if modified is None else modified - original,
                "threshold_id": tid,
                "threshold": threshold,
                "label_flipped": "" if modified is None else int((original >= threshold) != (modified >= threshold)),
            })
    return rows


def _run(model: FaceDetector, samples: list[Sample], output_dir: Path, cfg: dict, planned: list[Planned]) -> None:
    if not samples:
        raise ValueError("遮擋實驗至少需要一張影像")
    output_dir.mkdir(parents=True, exist_ok=True)
    roi_cfg = load_config()
    thresholds = threshold_table(model, cfg["threshold_ids"])
    segmenter = FaceSkinSegmenter()
    (output_dir / "occlusion_plan.json").write_text(
        json.dumps({
            "perturb_version": cfg["version"],
            "planned_perturbations": [p.perturbation_id for p in planned],
            "thresholds": thresholds,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "perturbations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for index, sample in enumerate(samples, start=1):
            rgb = load_rgb_image(sample.path)
            roi = compute_skin_roi(rgb, sample.sample_id, roi_cfg)
            sources = {}
            if roi.roi_failed:
                rgb = None
            else:
                sources = build_sources(rgb, roi, segmenter.visible_skin(rgb), sample.sample_id, planned, roi_cfg, cfg)
            writer.writerows(sample_rows(sample.sample_id, model.name, planned, sources, rgb,
                                         model.score_fake, thresholds))
            if index % 100 == 0 or index == len(samples):
                print(f"遮擋與平滑實驗進度：{index}/{len(samples)}", flush=True)


def run(model: FaceDetector, samples: list[Sample], output_dir: Path) -> None:
    """主實驗：全部遮擋與 strong 平滑。"""
    cfg = load_perturb_config()
    _run(model, samples, output_dir, cfg, occlusion_plan(cfg) + smoothing_plan(cfg, [cfg["smooth"]["strength"]]))


def run_strength(model: FaceDetector, samples: list[Sample], output_dir: Path) -> None:
    """平滑強度對照：light、medium。"""
    cfg = load_perturb_config()
    _run(model, samples, output_dir, cfg, smoothing_plan(cfg, cfg["smooth"]["sweep_strengths"]))
