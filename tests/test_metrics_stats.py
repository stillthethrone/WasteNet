import numpy as np
import pytest

from wastenet.classes import CLASSES, class_to_group
from wastenet.metrics import (
    classification_report,
    confusion_matrix,
    expected_calibration_error,
    fit_temperature,
    group_report,
    softmax,
    top_k_accuracy,
)
from wastenet.stats import bootstrap_ci, mcnemar, paired_bootstrap


def test_confusion_and_report():
    y = np.array([0, 0, 1, 2])
    p = np.array([0, 1, 1, 2])
    cm = confusion_matrix(y, p, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    rep = classification_report(y, p, names=["a", "b", "c"])
    assert rep["accuracy"] == 0.75
    assert rep["per_class"]["f1"].round(4).tolist() == [0.6667, 0.6667, 1.0]


def test_topk_and_ece():
    probs = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    y = np.array([1, 2])
    assert top_k_accuracy(probs, y, 1) == 0.0
    assert top_k_accuracy(probs, y, 2) == 1.0
    sure = np.eye(3)[[0, 1, 2]]
    assert expected_calibration_error(sure, np.array([0, 1, 2])) == 0.0


def test_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    n, k = 4000, 5
    true_logits = rng.normal(size=(n, k)) * 2
    y = np.array([rng.choice(k, p=row) for row in softmax(true_logits)])
    t = fit_temperature(true_logits * 3.0, y)   # model quá tự tin gấp 3 lần
    assert t == pytest.approx(3.0, rel=0.15)


def test_group_report_uses_vn_groups():
    groups = class_to_group()
    i_food, i_egg, i_can = CLASSES.index("food_waste"), CLASSES.index("eggshells"), CLASSES.index("aluminum_soda_cans")
    assert (groups["food_waste"], groups["eggshells"], groups["aluminum_soda_cans"]) == (2, 3, 1)
    rep = group_report(np.array([i_food, i_egg, i_can]), np.array([i_food, i_can, i_can]))
    assert rep["group_accuracy"] == pytest.approx(2 / 3)


def test_mcnemar_exact_and_chi2():
    a = np.array([1] * 10 + [0] * 2 + [1] * 50, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 50, bool)
    r = mcnemar(a, b)
    assert (r["b"], r["c"], r["method"]) == (10, 2, "exact")
    assert r["p_value"] == pytest.approx(0.0386, abs=1e-3)
    a = np.array([1] * 40 + [0] * 20, bool)
    b = np.array([0] * 40 + [1] * 20, bool)
    r = mcnemar(a, b)
    assert r["method"] == "chi2_cc" and r["statistic"] == pytest.approx((20 - 1) ** 2 / 60)


def test_bootstrap_intervals():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 600)
    pa = np.where(rng.random(600) < 0.7, y, (y + 1) % 3)
    pb = np.where(rng.random(600) < 0.8, y, (y + 1) % 3)
    acc = lambda t, p: float((t == p).mean())  # noqa: E731
    ci = bootstrap_ci(y, pa, acc, n_boot=500)
    assert ci["ci_low"] < ci["value"] < ci["ci_high"]
    d = paired_bootstrap(y, pa, pb, acc, n_boot=500, groups=np.arange(600) // 3)
    assert d["ci_low"] < d["diff"] < d["ci_high"] and d["diff"] > 0 and d["p_value"] < 0.05
    # không mẫu nào trái dấu: p nhỏ nhất là 2 / (n_boot + 1), không phải 0
    assert d["p_value"] == pytest.approx(2 / 501)
    same = paired_bootstrap(y, pa, pa, acc, n_boot=200)
    assert same["diff"] == 0.0 and same["p_value"] == 1.0
