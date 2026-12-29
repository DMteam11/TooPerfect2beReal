"""遮擋與平滑用的區域、隨機對照位置，以及平滑的羽化權重。

區域（共 9 個，皆為 H×W 布林遮罩）：
- eyes、mouth、cheeks：roi_v1 的遮罩。
- nose：roi_v1 設定檔的鼻子點位凸包，外擴像素與眼、嘴相同。
- forehead：DA 的 forehead_mask()，與 roi_v1 的 background、皮膚分割取交集；有效像素不足時不產生。
- left_half、right_half：臉部範圍中，以雙眼中點為界的左右兩半。
- skin：（臉頰 ∩ 可見皮膚）∪ 可見額頭，與 DA 的平滑實驗相同。
- background：roi_v1 的 background 扣掉可見皮膚與額頭的幾何範圍，與 DA 的平滑實驗相同。

對照是同形狀、同像素數的遮罩平移到別處：ctl 為任意位置，in 至少 90% 在臉部範圍內，out 至多 10%。
臉部範圍為 roi_v1 的 background 的補集，只到眉毛，所以額頭算臉外。
"""

from __future__ import annotations

import hashlib

import numpy as np

from experiments.features.face_geometry import eye_centers
from experiments.features.skin import SkinROI, forehead_mask, measure_skin
from experiments.occlusion.perturb import feather_alpha, match_background_alpha
from experiments.occlusion.roi import _dilate, _hull_mask, build_controls

INSIDE_MIN, OUTSIDE_MAX = 0.9, 0.1
MAX_TRIES = 5000


def face_area(roi: SkinROI) -> np.ndarray:
    return ~roi.masks["background"]


def build_regions(rgb: np.ndarray, roi: SkinROI, visible: np.ndarray, roi_cfg: dict) -> dict[str, np.ndarray]:
    """回傳 區域名稱 → 遮罩；無效的區域不列入。visible 為皮膚分割結果。"""
    metrics, visible_forehead = measure_skin(rgb, roi, visible)
    geometry = forehead_mask(roi.landmarks, rgb.shape[:2])
    left_eye, right_eye = eye_centers(roi.landmarks)
    left_side = np.arange(rgb.shape[1])[None, :] < (left_eye[0] + right_eye[0]) / 2
    face = face_area(roi)
    regions = {
        "eyes": roi.masks["eyes"],
        "mouth": roi.masks["mouth"],
        "nose": _dilate(_hull_mask(roi.landmarks, roi_cfg["nose"]["points"], *rgb.shape[:2]), roi_cfg["dilate_px"]),
        "cheeks": roi.masks["cheeks"],
        "left_half": face & left_side,
        "right_half": face & ~left_side,
        "skin": (roi.masks["cheeks"] & visible) | visible_forehead,
        "background": roi.masks["background"] & ~visible & ~geometry,
    }
    if metrics["forehead_laplacian_variance"] is not None:
        regions["forehead"] = visible_forehead
    return {name: mask for name, mask in regions.items() if mask.any()}


def control_seed(sample_id: str, region: str, kind: str) -> int:
    """各對照位置的亂數種子，只由圖、區域與對照種類決定。ctl 與 roi_v1 的 build_controls 相同。"""
    if kind == "ctl":
        text = f"{sample_id}|{region}"
    elif kind == "out" and region in ("eyes", "mouth"):
        text = f"2026|{sample_id}|{region}"
    else:
        text = f"2027{kind}|{sample_id}|{region}"
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def shift_mask(mask: np.ndarray, face: np.ndarray, kind: str, rng: np.random.Generator,
               max_tries: int = MAX_TRIES, allow_overlap: bool = False) -> np.ndarray | None:
    """把遮罩隨機平移到臉內（in）或臉外（out），不超出影像；找不到位置時回傳 None。"""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    for _ in range(max_tries):
        y = ys + int(rng.integers(-ys.min(), h - ys.max()))
        x = xs + int(rng.integers(-xs.min(), w - xs.max()))
        fraction = face[y, x].mean()
        fits = fraction >= INSIDE_MIN if kind == "in" else fraction <= OUTSIDE_MAX
        if fits and (allow_overlap or not mask[y, x].any()):
            shifted = np.zeros_like(mask)
            shifted[y, x] = True
            return shifted
    return None


def _face_control(mask: np.ndarray, face: np.ndarray, sample_id: str, region: str, kind: str) -> np.ndarray | None:
    rng = np.random.default_rng(control_seed(sample_id, region, kind))
    if kind == "out" and region in ("eyes", "mouth"):
        # 正式結果的眼、嘴臉外位置是接在一次臉內抽樣之後抽出的；保留這個順序才能重現同一位置。
        shift_mask(mask, face, "in", rng, max_tries=300, allow_overlap=True)
        return shift_mask(mask, face, "out", rng, max_tries=300, allow_overlap=True)
    return shift_mask(mask, face, kind, rng)


def place_masks(regions: dict[str, np.ndarray], face: np.ndarray, sample_id: str, roi_cfg: dict,
                region_kinds: dict[str, list[str]]) -> dict[tuple[str, str], np.ndarray]:
    """回傳 (區域, 位置) → 遮罩，位置為 real、ctl、in、out；放不下的對照不列入。"""
    anywhere, _ = build_controls(regions, sample_id, roi_cfg)
    placed: dict[tuple[str, str], np.ndarray | None] = {}
    for region, kinds in region_kinds.items():
        if region not in regions:
            continue
        for kind in kinds:
            if kind == "real":
                placed[region, kind] = regions[region]
            elif kind == "ctl":
                placed[region, kind] = anywhere.get(region)
            else:
                placed[region, kind] = _face_control(regions[region], face, sample_id, region, kind)
    return {key: mask for key, mask in placed.items() if mask is not None}


def smoothing_weights(regions: dict[str, np.ndarray], min_weight_pixels: int) -> tuple[np.ndarray, np.ndarray] | None:
    """平滑的羽化權重（皮膚, 背景對照）；依 DA 的有效條件，額頭無效或皮膚太小時回傳 None。"""
    if not {"forehead", "skin", "background"} <= regions.keys():
        return None
    skin = feather_alpha(regions["skin"])
    if np.count_nonzero(skin > 0.9) < min_weight_pixels:
        return None
    background = match_background_alpha(skin, regions["background"])
    return None if background is None else (skin, background)
