"""HSIANG 的像素層級擾動。

- occlude：遮罩內的像素改成固定灰階值（硬邊界，遮罩外不動）。
- 平滑：依 DA 的正式設定（da/tcav 的 tcav_intervention.py）。
  以亮度差 delta 乘上羽化權重 alpha 與強度，加回 RGB，遮罩外權重為 0 故不變。
  方法：frequency（Gaussian σ 0.5 與 3.5 的差）、bilateral（直徑 17、色彩 σ 0.09、空間 σ 5）。

參數一律由呼叫端或 perturb_v1.json 傳入。
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.color import rgb2gray

OCCLUDE = "occlude"
SMOOTH_METHODS = ("frequency", "bilateral")
FEATHER_PX = 6
# 與 DA 的 tcav_activations.py 相同：light、medium 共用濾波參數，只差混合權重。
AMOUNTS = {"light": 0.35, "medium": 0.65, "strong": 1.0}
FREQUENCY_SIGMAS = {"light": (0.5, 2.5), "medium": (0.5, 2.5), "strong": (0.5, 3.5)}    # (細, 粗)
BILATERAL_PARAMS = {"light": (13, 0.045, 3), "medium": (13, 0.045, 3), "strong": (17, 0.09, 5)}  # (直徑, 色彩 σ, 空間 σ)


def _check(rgb: np.ndarray, mask: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"需要 H×W×3 的 RGB uint8 影像，收到 {rgb.shape} {rgb.dtype}")
    if mask.dtype != bool or mask.shape != rgb.shape[:2]:
        raise ValueError(f"遮罩需為與影像同尺寸的 bool 陣列，收到 {mask.shape} {mask.dtype}")


def occlude(rgb: np.ndarray, mask: np.ndarray, fill: int) -> np.ndarray:
    """把遮罩內的像素全部改成同一個灰階值 fill（0–255）。"""
    _check(rgb, mask)
    if not 0 <= fill <= 255:
        raise ValueError(f"fill 必須在 0–255：{fill}")
    out = rgb.copy()
    out[mask] = fill
    return out


def feather_alpha(mask: np.ndarray) -> np.ndarray:
    """遮罩內由邊界向內 6 像素線性羽化，遮罩外為 0。與 DA 的 alpha 相同。"""
    return np.clip((distance_transform_edt(mask) - 1) / FEATHER_PX, 0, 1).astype(np.float32)


def smooth_edit(rgb: np.ndarray, alpha: np.ndarray, method: str, amount: float = 1.0,
                strength: str = "strong") -> np.ndarray:
    """依 DA 的公式做平滑。alpha 為羽化權重（0–1），amount 為混合權重，strength 決定濾波參數。"""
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
    edited = np.clip(np.rint(rgb + 255 * (alpha * amount)[..., None] * delta[..., None]), 0, 255)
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


def apply_perturbation(rgb: np.ndarray, mask: np.ndarray, method: str, **params) -> np.ndarray:
    """遮擋的分派。平滑請直接用 smooth_edit（需要羽化 alpha）。"""
    if method == OCCLUDE:
        if set(params) != {"fill"}:
            raise ValueError(f"occlude 只接受參數 fill，收到 {sorted(params)}")
        return occlude(rgb, mask, **params)
    raise ValueError(f"apply_perturbation 只處理 occlude；平滑請用 smooth_edit（收到 {method!r}）")
