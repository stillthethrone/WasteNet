"""Các độ đo đánh giá: accuracy, macro-F1, theo lớp, theo miền, theo nhóm rác Việt Nam, top-k, ECE."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .classes import CLASSES, class_to_group


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n: int = len(CLASSES)) -> np.ndarray:
    """Ma trận nhầm lẫn: hàng = nhãn thật, cột = dự đoán."""
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def top_k_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    topk = np.argpartition(-probs, k - 1, axis=1)[:, :k]
    return float((topk == y[:, None]).any(1).mean())


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """ECE với các khoảng độ tự tin đều nhau (Guo et al., 2017)."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n: int = len(CLASSES)) -> float:
    return float(f1_score(y_true, y_pred, labels=np.arange(n), average="macro", zero_division=0))


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None,
                          names: Sequence[str] = CLASSES) -> dict:
    """Từ điển độ đo tổng hợp + bảng theo lớp (per_class là DataFrame)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(names)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=np.arange(n), average=None,
                                                 zero_division=0)
    out = {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f.mean()),
        "macro_recall": float(r.mean()),       # = balanced accuracy
        "weighted_f1": float(np.average(f, weights=s)) if s.sum() else 0.0,
        "per_class": pd.DataFrame({"class": list(names), "precision": p, "recall": r, "f1": f, "support": s}),
        "confusion": confusion_matrix(y_true, y_pred, n),
    }
    if probs is not None:
        out.update({"top3_accuracy": top_k_accuracy(probs, y_true, 3),
                    "top5_accuracy": top_k_accuracy(probs, y_true, 5),
                    "nll": nll(probs, y_true), "ece": expected_calibration_error(probs, y_true)})
    return out


def group_report(y_true: np.ndarray, y_pred: np.ndarray, names: Sequence[str] = CLASSES) -> dict:
    """Độ chính xác khi quy về 3 nhóm theo Luật BVMT 2020 (1 tái chế, 2 thực phẩm, 3 còn lại)."""
    groups = class_to_group()
    g = np.array([groups[c] for c in names])
    gt, gp = g[np.asarray(y_true)], g[np.asarray(y_pred)]
    cm = pd.crosstab(pd.Series(gt, name="true_group"), pd.Series(gp, name="pred_group"))
    per_group = {int(k): float((gp[gt == k] == k).mean()) for k in np.unique(gt)}
    return {"group_accuracy": float((gt == gp).mean()), "group_recall": per_group, "group_confusion": cm}


def domain_report(df: pd.DataFrame) -> pd.DataFrame:
    """df có cột domain, y_true, y_pred -> accuracy và macro-F1 theo miền."""
    rows = []
    for dom, g in df.groupby("domain"):
        rows.append({"domain": dom, "n": len(g), "accuracy": float((g.y_true == g.y_pred).mean()),
                     "macro_f1": macro_f1(g.y_true.to_numpy(), g.y_pred.to_numpy())})
    return pd.DataFrame(rows)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017): tìm T > 0 cực tiểu NLL trên tập val."""
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(lambda log_t: nll(softmax(logits, float(np.exp(log_t))), y),
                          bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))
