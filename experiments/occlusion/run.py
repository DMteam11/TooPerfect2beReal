"""HSIANG 的遮擋與局部平滑實驗（第 3 步）。

對每張圖、每個區域產生一組修改後的圖，分別交給模型評分，輸出 perturbations.csv。
- 區域定義採用 DA 更新後的內容：eyes、mouth、cheeks 來自 roi_v1；forehead 來自 DA 的 forehead_mask()；
  skin = cheeks ∪ forehead；background = 原背景扣掉 forehead；另有左右半臉。
- 同面積隨機對照來自 roi.build_controls。
- 參數見 perturb_v1.json。平滑的 sigma 為 null 時不執行平滑，並記錄在 occlusion_plan.json。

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
from scipy.ndimage import binary_erosion

from data.manifest import Sample, load_rgb_image
from experiments.features.face_geometry import eye_centers
from experiments.features.skin import (
    MIN_FOREHEAD_FRACTION,
    MIN_FOREHEAD_PIXELS,
    compute_skin_roi,
    forehead_mask,
)
from experiments.occlusion.perturb import apply_perturbation
from experiments.occlusion.roi import build_controls, load_config
from models.base import FaceDetector

HERE = Path(__file__).resolve().parent
PERTURB_CONFIG = HERE / "perturb_v1.json"
PILOT_THRESHOLDS = HERE.parents[1] / "docs" / "validation" / "formal_results" / "pilot_thresholds_youden.json"

FIELDS = [
    "sample_id", "model", "perturbation_id", "region", "method", "strength", "seed",
    "roi_failed", "score_original", "score_modified", "delta_score",
    "threshold_id", "threshold", "label_flipped",
]
REGION_ORDER = ("eyes", "mouth", "cheeks", "forehead", "skin", "background", "left_half", "right_half")


@dataclass(frozen=True)
class Planned:
    """一組擾動的定義（與圖無關）。"""
    perturbation_id: str
    region: str
    method: str
    strength: str
    params: dict
    control: bool


def load_perturb_config(path: Path = PERTURB_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_plan(cfg: dict) -> tuple[list[Planned], list[str]]:
    """回傳 (要執行的擾動清單, 因未定案而略過的說明)。"""
    planned: list[Planned] = []
    skipped: list[str] = []
    variants: list[tuple[str, dict]] = []
    occlude = cfg["methods"]["occlude"]
    variants.append(("occlude", {"fill": int(occlude["fill"])}))
    for sigma in cfg["methods"]["smooth"]["sigmas"]:
        variants.append(("smooth", {"sigma": float(sigma)}))
    for region in REGION_ORDER:
        for method, params in variants:
            strength = str(params.get("fill", params.get("sigma")))
            for control in (False, True) if cfg["controls"]["enabled"] else (False,):
                kind = "ctl" if control else "real"
                pid = f"{region}|{kind}|{method}|{strength}"
                planned.append(Planned(pid, region, method, strength, params, control))
    return planned, skipped


def control_seed(sample_id: str, region: str) -> int:
    """與 roi.build_controls 使用的種子規則相同，記錄在 seed 欄位。"""
    return int(hashlib.sha256(f"{sample_id}|{region}".encode("utf-8")).hexdigest()[:8], 16)


def forehead_region(rgb: np.ndarray, roi, facial_skin: np.ndarray) -> np.ndarray | None:
    """DA 的額頭定義：幾何範圍 ∧ roi background ∧ 皮膚分割，且須通過有效像素門檻。"""
    estimated = forehead_mask(roi.landmarks, rgb.shape[:2]) & roi.masks["background"]
    forehead = estimated & facial_skin
    available = np.count_nonzero(binary_erosion(estimated))
    min_pixels = max(MIN_FOREHEAD_PIXELS, MIN_FOREHEAD_FRACTION * available)
    if np.count_nonzero(binary_erosion(forehead)) < min_pixels:
        return None
    return forehead


def region_masks(rgb: np.ndarray, roi, facial_skin: np.ndarray) -> dict[str, np.ndarray]:
    """依 DA 更新後的定義產生各區域遮罩；額頭不足時該區域不出現在字典中。"""
    forehead = forehead_region(rgb, roi, facial_skin)
    masks: dict[str, np.ndarray] = {
        "eyes": roi.masks["eyes"],
        "mouth": roi.masks["mouth"],
        "cheeks": roi.masks["cheeks"],
    }
    if forehead is not None:
        masks["forehead"] = forehead
        masks["skin"] = roi.masks["cheeks"] | forehead
        masks["background"] = roi.masks["background"] & ~forehead
    else:
        # 額頭不足時與 DA 的 measure_skin 相同：skin 只用臉頰，background 保持原樣。
        masks["skin"] = roi.masks["cheeks"].copy()
        masks["background"] = roi.masks["background"].copy()

    eye_left, eye_right = eye_centers(roi.landmarks)
    mid_x = (eye_left[0] + eye_right[0]) / 2
    face = ~roi.masks["background"]
    xs = np.arange(rgb.shape[1])[None, :]
    masks["left_half"] = face & (xs < mid_x)
    masks["right_half"] = face & (xs >= mid_x)
    return masks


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


def sample_rows(
    *,
    sample_id: str,
    model_name: str,
    planned: list[Planned],
    masks: dict[str, np.ndarray],
    controls: dict[str, np.ndarray],
    roi_failed: int,
    rgb: np.ndarray | None,
    score: Callable[[np.ndarray], float],
    thresholds: dict[str, float],
) -> list[dict]:
    """組出一張圖的所有列。roi_failed=1 或該區域缺少遮罩時，分數欄留空。"""
    rows: list[dict] = []
    score_original = None
    if not roi_failed and rgb is not None:
        score_original = float(score(rgb))

    for p in planned:
        mask = controls.get(p.region) if p.control else masks.get(p.region)
        score_mod = None
        if score_original is not None and mask is not None and bool(mask.any()):
            modified = apply_perturbation(rgb, mask, p.method, **p.params)
            score_mod = float(score(modified))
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
                "seed": control_seed(sample_id, p.region) if p.control else "",
                "roi_failed": roi_failed,
                "score_original": "" if score_original is None else score_original,
                "score_modified": "" if score_mod is None else score_mod,
                "delta_score": "" if delta is None else delta,
                "threshold_id": tid,
                "threshold": thr,
                "label_flipped": "" if flipped is None else flipped,
            })
    return rows


def run(model: FaceDetector, samples: list[Sample], output_dir: Path) -> None:
    if not samples:
        raise ValueError("遮擋實驗至少需要一張影像")
    output_dir.mkdir(parents=True, exist_ok=True)

    perturb_cfg = load_perturb_config()
    roi_cfg = load_config()
    planned, skipped = build_plan(perturb_cfg)
    thresholds = threshold_table(model, perturb_cfg["active_threshold_ids"])

    from experiments.features.face_skin import FaceSkinSegmenter
    segmenter = FaceSkinSegmenter()

    (output_dir / "occlusion_plan.json").write_text(
        json.dumps({
            "perturb_version": perturb_cfg["version"],
            "planned_perturbations": [p.perturbation_id for p in planned],
            "skipped": skipped,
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
                    masks={}, controls={}, roi_failed=1, rgb=None,
                    score=model.score_fake, thresholds=thresholds,
                )
            else:
                facial = segmenter.visible_skin(rgb)
                masks = region_masks(rgb, roi, facial)
                controls, _ = build_controls(masks, sample.sample_id, roi_cfg)
                rows = sample_rows(
                    sample_id=sample.sample_id, model_name=model.name, planned=planned,
                    masks=masks, controls=controls, roi_failed=0, rgb=rgb,
                    score=model.score_fake, thresholds=thresholds,
                )
            writer.writerows(rows)
            if index % 100 == 0 or index == len(samples):
                print(f"遮擋實驗進度：{index}/{len(samples)}", flush=True)
