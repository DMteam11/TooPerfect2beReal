"""Skin feature definitions for the ROI v1 landmark coordinates."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, laplace
from skimage.color import rgb2lab, rgb2gray

from experiments.features.face_geometry import eye_centers
from experiments.occlusion.roi import build_masks, detect_face


MIN_PIXELS = 16
MIN_FOREHEAD_PIXELS = 32
MIN_FOREHEAD_FRACTION = 0.10
METRIC_FIELDS = (
    "skin_smoothness",
    "cheek_laplacian_variance",
    "forehead_laplacian_variance",
    "skin_tone_uniformity",
    "cheek_lab_std",
    "forehead_lab_std",
)
SKIN_QA_FIELDS = (
    "forehead_visible_fraction",
    "cheek_valid_pixels",
    "forehead_valid_pixels",
    "cheek_color_pixels",
    "forehead_color_pixels",
)


@dataclass
class SkinROI:
    sample_id: str
    landmarks: np.ndarray | None
    masks: dict[str, np.ndarray]
    failure_reason: str | None

    @property
    def roi_failed(self) -> int:
        return int(self.landmarks is None)


def compute_skin_roi(rgb: np.ndarray, sample_id: str, config: dict) -> SkinROI:
    """Reuse the shared landmark detector and facial masks for skin features."""
    landmarks, _, _, reason = detect_face(rgb, config)
    masks = build_masks(landmarks, config, *rgb.shape[:2]) if landmarks is not None else {}
    return SkinROI(sample_id, landmarks, masks, reason)


def forehead_mask(landmarks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Estimate a forehead mask using brow width, eye orientation and face height."""
    left_eye, right_eye = eye_centers(landmarks)
    eye_center = (left_eye + right_eye) / 2
    eye_vector = right_eye - left_eye
    eye_distance = np.linalg.norm(eye_vector)
    height, width = shape
    if eye_distance < 1:
        return np.zeros(shape, dtype=bool)

    horizontal = eye_vector / eye_distance
    downward = np.array([-horizontal[1], horizontal[0]])
    brows = landmarks[17:27] - eye_center
    brow_x, brow_y = brows @ horizontal, brows @ downward
    order = np.argsort(brow_x)
    x = np.linspace(brow_x.min() - 0.08 * eye_distance, brow_x.max() + 0.08 * eye_distance, 17)
    bottom = np.interp(x, brow_x[order], brow_y[order]) - 0.04 * eye_distance
    eye_to_chin = (landmarks[8] - eye_center) @ downward
    depth = np.clip(0.40 * eye_to_chin, 0.55 * eye_distance, 0.90 * eye_distance)
    # An ellipse gives the sides a rounded taper toward the upper forehead.
    relative_x = np.linspace(-1, 1, len(x))
    top = bottom.min() - depth * np.sqrt(1 - (0.97 * relative_x) ** 2)
    outline_x = np.concatenate((x, x[::-1]))
    outline_y = np.concatenate((bottom, top[::-1]))
    polygon = eye_center + outline_x[:, None] * horizontal + outline_y[:, None] * downward
    mask = Image.new("L", (width, height))
    ImageDraw.Draw(mask).polygon([tuple(point) for point in polygon], fill=255)
    return np.asarray(mask, dtype=bool)


def _area_weighted(*regions: tuple[float | None, int]) -> float | None:
    eligible = [(value, pixels) for value, pixels in regions if value is not None]
    if not eligible:
        return None
    return sum(value * pixels for value, pixels in eligible) / sum(pixels for _, pixels in eligible)


def _lab_std(pixels: np.ndarray) -> float | None:
    if len(pixels) < MIN_PIXELS:
        return None
    return float(np.sqrt(np.mean(rgb2lab(pixels).var(axis=0))))


def measure_skin(
    rgb: np.ndarray, roi: SkinROI, facial_skin: np.ndarray | None
) -> tuple[dict, np.ndarray]:
    """Measure texture and color in the skin regions of the input image."""
    forehead = np.zeros(rgb.shape[:2], dtype=bool)
    if roi.landmarks is None:
        return dict.fromkeys(METRIC_FIELDS + SKIN_QA_FIELDS), forehead

    if facial_skin is None or facial_skin.shape != rgb.shape[:2]:
        raise ValueError("皮膚分割遮罩必須與輸入影像的尺寸相同")
    estimated = forehead_mask(roi.landmarks, rgb.shape[:2]) & roi.masks["background"]
    forehead = estimated & facial_skin
    # Keep the Laplacian stencil inside each ROI so mask boundaries add no edges.
    gray_laplacian = laplace(rgb2gray(rgb))
    cheek_values = gray_laplacian[binary_erosion(roi.masks["cheeks"])]
    cheek = float(cheek_values.var()) if cheek_values.size >= MIN_PIXELS else None
    forehead_values = gray_laplacian[binary_erosion(forehead)]
    available_pixels = np.count_nonzero(binary_erosion(estimated))
    min_pixels = max(MIN_FOREHEAD_PIXELS, MIN_FOREHEAD_FRACTION * available_pixels)
    forehead_variance = float(forehead_values.var()) if forehead_values.size >= min_pixels else None
    smoothness = _area_weighted((cheek, cheek_values.size), (forehead_variance, forehead_values.size))

    cheek_colors = rgb[roi.masks["cheeks"]]
    forehead_colors = rgb[forehead]
    cheek_lab = _lab_std(cheek_colors)
    forehead_lab = _lab_std(forehead_colors) if forehead_variance is not None else None
    uniformity = _area_weighted((cheek_lab, len(cheek_colors)), (forehead_lab, len(forehead_colors)))

    estimated_pixels = np.count_nonzero(estimated)
    return {
        "skin_smoothness": smoothness,
        "cheek_laplacian_variance": cheek,
        "forehead_laplacian_variance": forehead_variance,
        "skin_tone_uniformity": uniformity,
        "cheek_lab_std": cheek_lab,
        "forehead_lab_std": forehead_lab,
        "forehead_visible_fraction": np.count_nonzero(forehead) / estimated_pixels if estimated_pixels else None,
        "cheek_valid_pixels": cheek_values.size,
        "forehead_valid_pixels": forehead_values.size,
        "cheek_color_pixels": len(cheek_colors),
        "forehead_color_pixels": len(forehead_colors),
    }, forehead
