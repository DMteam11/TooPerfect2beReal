"""HSIANG 的遮擋與平滑實驗（第 3 步）。

- 遮擋：對 8 個區域各做一次硬遮罩（灰階 127），並與同面積隨機對照比較。
- 平滑：依 DA 的正式設定，只做實驗組（皮膚：臉頰與可見皮膚、可見額頭）與對照組（背景，權重與皮膚匹配）。
  方法為 frequency 與 bilateral，強度只用 strong。
- 兩組門檻（official、pilot_youden）各產生一列。

列的單位是 (sample, perturbation, threshold_id)。ROI 失敗或區域不足時，該列保留但分數欄留空。
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from data.manifest import Sample, load_rgb_image
from experiments.features.face_geometry import eye_centers
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.skin import compute_skin_roi, forehead_mask, measure_skin
from experiments.occlusion.perturb import (
    AMOUNTS,
    OCCLUDE,
    SMOOTH_METHODS,
    apply_perturbation,
    feather_alpha,
    match_background_alpha,
    smooth_edit,
)
from experiments.occlusion.roi import build_controls, load_config
from models.base import FaceDetector

HERE = Path(__file__).resolve().parent
PERTURB_CONFIG = HERE / "perturb_v1.json"
STRENGTH_CONFIG = HERE / "perturb_strength_v1.json"
PILOT_THRESHOLDS = HERE.parents[1] / "docs" / "validation" / "formal_results" / "pilot_thresholds_youden.json"

FIELDS = [
    "sample_id", "model", "perturbation_id", "region", "method", "strength", "seed",
    "roi_failed", "score_original", "score_modified", "delta_score",
    "threshold_id", "threshold", "label_flipped",
]
OCCLUSION_REGIONS = ("eyes", "mouth", "cheeks", "forehead", "skin", "background", "left_half", "right_half")
SMOOTH_TARGETS = (("skin", "real"), ("background", "ctl"))
STRENGTH = "strong"


@dataclass(frozen=True)
class Planned:
    """一組擾動的定義（與圖無關）。kind 為 real（實驗組）或 ctl（對照）。"""
    perturbation_id: str
    region: str
    kind: str
    method: str
    strength: str
    params: dict


def load_perturb_config(path: Path = PERTURB_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def smooth_strengths(cfg: dict) -> list[str]:
    """設定檔要跑的平滑強度；perturb_v1 只有單一的 strength。"""
    smooth = cfg["methods"]["smooth"]
    return list(smooth.get("strengths", [smooth.get("strength", STRENGTH)]))


def build_plan(cfg: dict) -> list[Planned]:
    planned: list[Planned] = []
    if "occlude" in cfg["methods"]:
        fill = int(cfg["methods"]["occlude"]["fill"])
        for region in OCCLUSION_REGIONS:
            for kind in ("real", "ctl") if cfg["controls"]["enabled"] else ("real",):
                planned.append(Planned(f"{region}|{kind}|{OCCLUDE}|{fill}", region, kind,
                                       OCCLUDE, str(fill), {"fill": fill}))
    for method in cfg["methods"]["smooth"]["methods"]:
        if method not in SMOOTH_METHODS:
            raise ValueError(f"擾動設定含未知平滑方法 {method!r}")
        for strength in smooth_strengths(cfg):
            for region, kind in SMOOTH_TARGETS:
                planned.append(Planned(f"{region}|{kind}|{method}|{strength}", region, kind,
                                       method, strength, {"amount": AMOUNTS[strength]}))
    return planned


def control_seed(sample_id: str, region: str) -> int:
    """與 roi.build_controls 使用的種子規則相同，記錄在 seed 欄位。"""
    return int(hashlib.sha256(f"{sample_id}|{region}".encode("utf-8")).hexdigest()[:8], 16)


def build_sources(rgb: np.ndarray, roi, visible: np.ndarray, cfg_roi: dict, perturb_cfg: dict,
                  sample_id: str) -> dict[str, np.ndarray]:
    """回傳 perturbation_id → 輸入（遮擋為 bool 遮罩，平滑為 float 羽化權重）。缺少者即為不可用。"""
    metrics, forehead_raw = measure_skin(rgb, roi, visible)
    forehead_ok = metrics["forehead_laplacian_variance"] is not None
    forehead = forehead_raw if forehead_ok else None

    skin_mask = (roi.masks["cheeks"] & visible) | forehead_raw
    geometry = forehead_mask(roi.landmarks, rgb.shape[:2])
    eligible = roi.masks["background"] & ~visible & ~geometry

    eye_left, eye_right = eye_centers(roi.landmarks)
    mid_x = (eye_left[0] + eye_right[0]) / 2
    face = ~roi.masks["background"]
    xs = np.arange(rgb.shape[1])[None, :]

    masks: dict[str, np.ndarray] = {
        "eyes": roi.masks["eyes"],
        "mouth": roi.masks["mouth"],
        "cheeks": roi.masks["cheeks"],
        "skin": skin_mask,
        "background": eligible,
        "left_half": face & (xs < mid_x),
        "right_half": face & (xs >= mid_x),
    }
    if forehead is not None:
        masks["forehead"] = forehead

    sources: dict[str, np.ndarray] = {}
    controls: dict[str, np.ndarray] = {}
    if perturb_cfg["controls"]["enabled"]:
        controls, _ = build_controls({k: v for k, v in masks.items()}, sample_id, cfg_roi)

    occlude_cfg = perturb_cfg["methods"].get("occlude")
    fill = int(occlude_cfg["fill"]) if occlude_cfg else 0
    for region in OCCLUSION_REGIONS if occlude_cfg else ():
        if region in masks and masks[region].any():
            sources[f"{region}|real|{OCCLUDE}|{fill}"] = masks[region]
        if region in controls:
            sources[f"{region}|ctl|{OCCLUDE}|{fill}"] = controls[region]

    # DA 的有效條件：額頭 Laplacian 有效，且羽化後權重 > 0.9 的像素至少 300 個。
    min_weight_pixels = int(perturb_cfg["skin_validity"]["min_forehead_weight_pixels"])
    alpha = feather_alpha(skin_mask)
    skin_valid = forehead_ok and np.count_nonzero(alpha > 0.9) >= min_weight_pixels
    if skin_valid:
        background_alpha = match_background_alpha(alpha, eligible)
        if background_alpha is not None:
            for method in SMOOTH_METHODS:
                for strength in smooth_strengths(perturb_cfg):
                    sources[f"skin|real|{method}|{strength}"] = alpha
                    sources[f"background|ctl|{method}|{strength}"] = background_alpha
    return sources


def threshold_table(model: FaceDetector, active_ids: list[str]) -> dict[str, float]:
    table: dict[str, float] = {}
    for tid in active_ids:
        if tid == "official":
            table[tid] = float(model.threshold)
        elif tid == "pilot_youden":
            payload = json.loads(PILOT_THRESHOLDS.read_text(encoding="utf-8"))
            table[tid] = float(payload["models"][model.name]["candidate_threshold"])
        else:
            raise ValueError(f"未知的 threshold_id {tid!r}")
    return table


def _modified(rgb: np.ndarray, p: Planned, source: np.ndarray) -> np.ndarray:
    if p.method == OCCLUDE:
        return apply_perturbation(rgb, source, OCCLUDE, **p.params)
    return smooth_edit(rgb, source, p.method, amount=p.params["amount"], strength=p.strength)


def sample_rows(
    *,
    sample_id: str,
    model_name: str,
    planned: list[Planned],
    sources: dict[str, np.ndarray],
    roi_failed: int,
    rgb: np.ndarray | None,
    score: Callable[[np.ndarray], float],
    thresholds: dict[str, float],
) -> list[dict]:
    """組出一張圖的所有列。roi_failed=1 或該輸入不可用時，分數欄留空。"""
    rows: list[dict] = []
    score_original = None
    if not roi_failed and rgb is not None:
        score_original = float(score(rgb))

    for p in planned:
        source = None if roi_failed else sources.get(p.perturbation_id)
        score_mod = None
        if score_original is not None and source is not None:
            usable = bool(source.any()) if source.dtype == bool else bool(source.max() > 0)
            if usable:
                score_mod = float(score(_modified(rgb, p, source)))
        delta = None if score_mod is None else score_mod - score_original
        for tid, thr in thresholds.items():
            flipped = None
            if score_mod is not None:
                flipped = int((score_original >= thr) != (score_mod >= thr))
            rows.append({
                "sample_id": sample_id,
                "model": model_name,
                "perturbation_id": p.perturbation_id,
                "region": p.region,
                "method": p.method,
                "strength": p.strength,
                "seed": control_seed(sample_id, p.region) if (p.kind == "ctl" and p.method == OCCLUDE) else "",
                "roi_failed": roi_failed,
                "score_original": "" if score_original is None else score_original,
                "score_modified": "" if score_mod is None else score_mod,
                "delta_score": "" if delta is None else delta,
                "threshold_id": tid,
                "threshold": thr,
                "label_flipped": "" if flipped is None else flipped,
            })
    return rows


def run_strength(model: FaceDetector, samples: list[Sample], output_dir: Path) -> None:
    """強度對照：只跑平滑的 light、medium（strong 已在主實驗）。"""
    run(model, samples, output_dir, config_path=STRENGTH_CONFIG)


def run(model: FaceDetector, samples: list[Sample], output_dir: Path,
        config_path: Path = PERTURB_CONFIG) -> None:
    if not samples:
        raise ValueError("遮擋實驗至少需要一張影像")
    output_dir.mkdir(parents=True, exist_ok=True)

    perturb_cfg = load_perturb_config(config_path)
    roi_cfg = load_config()
    planned = build_plan(perturb_cfg)
    thresholds = threshold_table(model, perturb_cfg["active_threshold_ids"])
    segmenter = FaceSkinSegmenter()

    (output_dir / "occlusion_plan.json").write_text(
        json.dumps({
            "perturb_version": perturb_cfg["version"],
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
            if roi.roi_failed:
                rows = sample_rows(
                    sample_id=sample.sample_id, model_name=model.name, planned=planned,
                    sources={}, roi_failed=1, rgb=None, score=model.score_fake, thresholds=thresholds,
                )
            else:
                visible = segmenter.visible_skin(rgb)
                sources = build_sources(rgb, roi, visible, roi_cfg, perturb_cfg, sample.sample_id)
                rows = sample_rows(
                    sample_id=sample.sample_id, model_name=model.name, planned=planned,
                    sources=sources, roi_failed=0, rgb=rgb, score=model.score_fake, thresholds=thresholds,
                )
            writer.writerows(rows)
            if index % 100 == 0 or index == len(samples):
                print(f"遮擋與平滑實驗進度：{index}/{len(samples)}", flush=True)
