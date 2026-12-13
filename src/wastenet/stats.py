"""Kiểm định thống kê khi so sánh hai model trên cùng tập test.

* McNemar (Dietterich, 1998) cho accuracy trên các cặp dự đoán của cùng ảnh.
* Bootstrap ghép cặp cho hiệu số độ đo (accuracy, macro-F1). Nếu có mã cụm ảnh trùng, lấy mẫu lại
  theo cụm (cluster bootstrap) vì ảnh trong cùng cụm không độc lập.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray, exact_below: int = 25) -> dict:
    """b = A đúng B sai, c = A sai B đúng. Dùng kiểm định nhị thức chính xác khi b + c < exact_below,
    ngược lại dùng chi bình phương có hiệu chỉnh liên tục."""
    a, b_ = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    if a.shape != b_.shape:
        raise ValueError("hai mảng phải cùng kích thước (cùng ảnh, cùng thứ tự)")
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "method": "none", "statistic": 0.0, "p_value": 1.0}
    if n < exact_below:
        p = stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
        return {"b": b, "c": c, "method": "exact", "statistic": float(min(b, c)), "p_value": float(p)}
    chi2 = (abs(b - c) - 1) ** 2 / n
    return {"b": b, "c": c, "method": "chi2_cc", "statistic": float(chi2), "p_value": float(stats.chi2.sf(chi2, 1))}


def _resample_index(rng: np.random.Generator, n: int, groups: np.ndarray | None) -> np.ndarray:
    if groups is None:
        return rng.integers(0, n, n)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    pick = rng.integers(0, len(uniq), len(uniq))
    return np.concatenate([members[k] for k in pick])


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, metric: Callable[[np.ndarray, np.ndarray], float],
                 n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
                 groups: np.ndarray | None = None) -> dict:
    """Khoảng tin cậy percentile cho một độ đo của một model."""
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for k in range(n_boot):
        idx = _resample_index(rng, len(y), groups)
        vals[k] = metric(y[idx], pred[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"value": float(metric(y, pred)), "ci_low": float(lo), "ci_high": float(hi)}


def paired_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                     metric: Callable[[np.ndarray, np.ndarray], float], n_boot: int = 2000,
                     alpha: float = 0.05, seed: int = 0, groups: np.ndarray | None = None) -> dict:
    """Khoảng tin cậy của hiệu metric(B) - metric(A) trên cùng các mẫu lấy lại.

    p_value hai phía ước lượng bằng tỉ lệ mẫu có hiệu trái dấu với hiệu quan sát, có hiệu chỉnh +1 cho
    ước lượng Monte Carlo (Davison & Hinkley, 1997), nhân 2, chặn ở 1. Nhờ +1, p_value không bao giờ bằng 0:
    nhỏ nhất là 2 / (n_boot + 1), nên báo cáo "p < ..." thay vì "p = 0" khi không mẫu nào trái dấu.
    """
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        idx = _resample_index(rng, len(y), groups)
        diffs[k] = metric(y[idx], pred_b[idx]) - metric(y[idx], pred_a[idx])
    observed = metric(y, pred_b) - metric(y, pred_a)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    opposite = (diffs <= 0) if observed >= 0 else (diffs >= 0)
    p = 2 * (opposite.sum() + 1) / (n_boot + 1)
    return {"diff": float(observed), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(1.0, p))}
