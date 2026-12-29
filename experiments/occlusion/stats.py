"""分析共用的統計方法。信賴區間一律為 percentile bootstrap，以 identity_key 為抽樣單位。"""

from __future__ import annotations

import numpy as np

# 小於 1 的最大 float32：模型輸出為 float32，極高的分數會進位成 1。
TOP_SCORE = float(np.nextafter(np.float32(1), np.float32(0)))


def logit(p: np.ndarray) -> np.ndarray:
    """分數轉 logit。進位成 1 的分數以 TOP_SCORE 計算（會低估變化量）；極小值不截斷，0 或超出範圍則中止。"""
    p = np.asarray(p, dtype=float)
    if ((p <= 0) | (p > 1)).any():
        raise ValueError("分數須大於 0 且不超過 1，才能轉換成 logit")
    p = np.minimum(p, TOP_SCORE)
    return np.log(p) - np.log1p(-p)


def cluster_draws(keys: np.ndarray, n_boot: int, seed: int) -> tuple[dict, np.ndarray]:
    """以 identity_key 為抽樣單位。回傳 key → 欄號，以及 (n_boot, 身分數) 的抽中次數。"""
    unique = np.unique(keys)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=n_boot)
    return {key: i for i, key in enumerate(unique)}, counts.astype(np.int32)


def bootstrap_mean_median(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """weights 為 (n_boot, n)：每次重抽中各筆資料出現的次數。回傳每次的平均與中位數。

    沒抽到任何有效樣本的重抽（只可能發生在極小的分組）會略過。
    """
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[:, order]
    w = w[w.sum(axis=1) > 0]
    cumulative = w.cumsum(axis=1)
    total = cumulative[:, -1]
    means = (w @ v) / total
    # 展開後第 (total-1)//2 與 total//2 個值的平均，與 np.median 相同。
    low = (cumulative <= ((total - 1) // 2)[:, None]).sum(axis=1)
    high = (cumulative <= (total // 2)[:, None]).sum(axis=1)
    return means, (v[low] + v[high]) / 2


def weighted_auc(is_fake: np.ndarray, score: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """每一列權重各算一個 ROC-AUC（同分算一半）。只抽到單一類別的重抽為 NaN。"""
    order = np.argsort(score, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(score[order]) != 0])
    w, fake = weights[:, order], is_fake[order]
    positives = np.add.reduceat(w * fake, starts, axis=1)
    negatives = np.add.reduceat(w * ~fake, starts, axis=1)
    below = negatives.cumsum(axis=1) - negatives
    pairs = positives.sum(axis=1, dtype=float) * negatives.sum(axis=1)
    wins = (positives * (below + negatives / 2)).sum(axis=1)
    return np.divide(wins, pairs, out=np.full(len(w), np.nan), where=pairs > 0)


def interval(draws: np.ndarray) -> tuple[float, float]:
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down 校正後的 p 值，順序與輸入相同。"""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out
