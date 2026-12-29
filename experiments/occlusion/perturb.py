"""像素層級的改圖方法：四種遮擋填法與兩種平滑。遮罩（或權重 0）以外的像素一律不變。

遮擋（occlude），填法代號：
- 127：灰階 127。
- blur12：整張圖做 Gaussian 模糊（半徑 12）後，取遮罩內的像素。
- ring：遮罩外 3–8 像素一圈的平均色。
- inpaint：cv2 Telea（半徑 5），由周圍像素往內推估。

平滑（smooth_edit），依 DA 的正式設定（tcav_intervention.py）：
以亮度差乘上羽化權重與混合權重，加回 RGB。frequency 為兩個 Gaussian 的差，bilateral 為雙邊濾波。
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.color import rgb2gray

OCCLUDE = "occlude"
FILLS = ("127", "blur12", "ring", "inpaint")
BLUR_RADIUS = 12
RING_INNER, RING_OUTER = 2, 8
INPAINT_RADIUS = 5

SMOOTH_METHODS = ("frequency", "bilateral")
FEATHER_PX = 6
# light、medium 共用濾波參數，只差混合權重；strong 另用較強的濾波。
AMOUNTS = {"light": 0.35, "medium": 0.65, "strong": 1.0}
FREQUENCY_SIGMAS = {"light": (0.5, 2.5), "medium": (0.5, 2.5), "strong": (0.5, 3.5)}    # (細, 粗)
BILATERAL_PARAMS = {"light": (13, 0.045, 3), "medium": (13, 0.045, 3), "strong": (17, 0.09, 5)}  # (直徑, 色彩 σ, 空間 σ)


def _check(rgb: np.ndarray, mask: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"需要 H×W×3 的 RGB uint8 影像，收到 {rgb.shape} {rgb.dtype}")
    if mask.dtype != bool or mask.shape != rgb.shape[:2]:
        raise ValueError(f"遮罩需為與影像同尺寸的 bool 陣列，收到 {mask.shape} {mask.dtype}")


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def blur_image(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(BLUR_RADIUS)))


def occlude(rgb: np.ndarray, mask: np.ndarray, fill: str, blurred: np.ndarray | None = None) -> np.ndarray:
    """把遮罩內的像素換成指定填法。blurred 可傳入先算好的 blur_image(rgb)，避免重複計算。"""
    _check(rgb, mask)
    if fill not in FILLS:
        raise ValueError(f"未知的填法 {fill!r}；可用：{', '.join(FILLS)}")
    if not mask.any():
        raise ValueError("遮罩是空的")
    out = rgb.copy()
    if fill == "127":
        out[mask] = 127
    elif fill == "blur12":
        out[mask] = (blur_image(rgb) if blurred is None else blurred)[mask]
    elif fill == "ring":
        ring = _dilate(mask, RING_OUTER) & ~_dilate(mask, RING_INNER)
        if not ring.any():
            raise ValueError("ring 填法找不到周圍像素")
        out[mask] = rgb[ring].mean(axis=0).astype(np.uint8)
    else:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, mask.astype(np.uint8) * 255, INPAINT_RADIUS, cv2.INPAINT_TELEA)
        out[mask] = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)[mask]
    return out


def feather_alpha(mask: np.ndarray) -> np.ndarray:
    """遮罩內由邊界向內 6 像素線性羽化，遮罩外為 0。與 DA 的 alpha 相同。"""
    return np.clip((distance_transform_edt(mask) - 1) / FEATHER_PX, 0, 1).astype(np.float32)


def smooth_edit(rgb: np.ndarray, alpha: np.ndarray, method: str, strength: str = "strong") -> np.ndarray:
    """平滑皮膚或背景。alpha 為羽化權重（0–1），strength 決定濾波參數與混合權重。"""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("需要 H×W×3 的 RGB uint8 影像")
    if alpha.shape != rgb.shape[:2]:
        raise ValueError("alpha 尺寸須與影像相同")
    lum = rgb2gray(rgb).astype(np.float32)
    if method == "frequency":
        fine, coarse = FREQUENCY_SIGMAS[strength]
        delta = gaussian_filter(lum, coarse) - gaussian_filter(lum, fine)
    elif method == "bilateral":
        diameter, sigma_color, sigma_space = BILATERAL_PARAMS[strength]
        delta = cv2.bilateralFilter(lum, diameter, sigma_color, sigma_space) - lum
    else:
        raise ValueError(f"未知的平滑方法 {method!r}；可用：{', '.join(SMOOTH_METHODS)}")
    edited = np.clip(np.rint(rgb + 255 * (alpha * AMOUNTS[strength])[..., None] * delta[..., None]), 0, 255)
    return edited.astype(np.uint8)


def match_background_alpha(alpha: np.ndarray, eligible: np.ndarray) -> np.ndarray | None:
    """背景對照的權重：與皮膚權重分布完全相同，較大的權重放在離邊界較深的背景。與 DA 相同。"""
    weights = np.sort(alpha[alpha > 0])
    positions = np.flatnonzero(eligible)
    if len(positions) < len(weights):
        return None
    depth = distance_transform_edt(np.pad(eligible, 1))[1:-1, 1:-1].ravel()
    order = np.argsort(depth[positions], kind="stable")[-len(weights):]
    matched = np.zeros(alpha.size, dtype=alpha.dtype)
    matched[positions[order]] = weights
    return matched.reshape(alpha.shape)
