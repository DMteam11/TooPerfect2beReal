"""HSIANG 的像素層級擾動：只改寫遮罩內的像素，遮罩外保持不變。

參數（灰階值、模糊 sigma）一律由呼叫端傳入，本模組不寫死任何數值。
共用平滑規格尚未由 DA 定案前，正式交付不得使用暫定值。
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

METHODS = ("occlude", "smooth")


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


def smooth(rgb: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """對整張圖做高斯模糊，只把遮罩內的結果寫回；遮罩外保持原樣。"""
    _check(rgb, mask)
    if sigma <= 0:
        raise ValueError(f"sigma 必須大於 0：{sigma}")
    blurred = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(radius=sigma)))
    out = rgb.copy()
    out[mask] = blurred[mask]
    return out


def apply_perturbation(rgb: np.ndarray, mask: np.ndarray, method: str, **params) -> np.ndarray:
    """依方法名稱套用擾動。method 只能是 METHODS 之一，參數需與方法相符。"""
    if method == "occlude":
        if set(params) != {"fill"}:
            raise ValueError(f"occlude 只接受參數 fill，收到 {sorted(params)}")
        return occlude(rgb, mask, **params)
    if method == "smooth":
        if set(params) != {"sigma"}:
            raise ValueError(f"smooth 只接受參數 sigma，收到 {sorted(params)}")
        return smooth(rgb, mask, **params)
    raise ValueError(f"未知的擾動方法 {method!r}；可用：{', '.join(METHODS)}")
