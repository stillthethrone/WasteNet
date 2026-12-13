import pandas as pd
import pytest

from wastenet.classes import CLASSES
from wastenet.data.splits import (
    EXCLUDED,
    SplitConfig,
    check_split,
    load_review,
    make_split,
    review_cross_label,
    stale_review_rows,
)


def _manifest() -> pd.DataFrame:
    rows = []
    for c in CLASSES:
        for dom, n in (("default", 40), ("real_world", 20)):
            rows += [(f"{c}/{dom}/{k}.png", c, dom, "any", "src") for k in range(n)]
        rows += [(f"{c}/external/{k}.png", c, "external", "train_only", "ext") for k in range(5)]
    return pd.DataFrame(rows, columns=["path", "label", "domain", "split_policy", "source"])


def _links() -> pd.DataFrame:
    a, b = CLASSES[0], CLASSES[1]
    rows = [
        # cụm 3 ảnh core của lớp a (bắc cầu)
        (f"{a}/default/0.png", f"{a}/default/1.png", "pixel"),
        (f"{a}/default/1.png", f"{a}/real_world/0.png", "content"),
        # ảnh train-only trùng với ảnh core
        (f"{a}/external/0.png", f"{a}/default/0.png", "pixel"),
        # cặp nối khác nhãn: cùng một ảnh (xem tay: conflict)
        (f"{a}/default/5.png", f"{b}/default/5.png", "pixel"),
        # cặp nối khác nhãn: hai vật thể khác nhau, chỉ trông giống (xem tay: ok)
        (f"{a}/default/6.png", f"{b}/default/6.png", "pixel"),
        # cặp nối khác nhãn bằng CNN, chưa ai xem
        (f"{a}/default/7.png", f"{b}/default/7.png", "content"),
    ]
    return pd.DataFrame(rows, columns=["path_a", "path_b", "evidence"])


def _review() -> pd.DataFrame:
    a, b = CLASSES[0], CLASSES[1]
    rows = [
        # ghi ngược chiều so với links: so khớp không được phụ thuộc thứ tự trong cặp
        (f"{b}/default/5.png", f"{a}/default/5.png", b, a, "conflict", "cùng ảnh"),
        (f"{a}/default/6.png", f"{b}/default/6.png", a, b, "ok", "hai sản phẩm khác nhau"),
    ]
    return pd.DataFrame(rows, columns=["path_a", "path_b", "label_a", "label_b", "verdict", "note"])


def test_clusters_stay_together_and_ratios_hold():
    df = make_split(_manifest(), _links(), SplitConfig(seed=0))
    a = CLASSES[0]
    cluster = df.set_index("path").loc[[f"{a}/default/0.png", f"{a}/default/1.png", f"{a}/real_world/0.png"]]
    assert cluster["split"].nunique() == 1 and cluster["cluster"].nunique() == 1
    core = df[(df.split_policy == "any") & (df.split != EXCLUDED)]
    frac = core["split"].value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.70, abs=0.02)
    assert frac["val"] == pytest.approx(0.15, abs=0.02)
    assert frac["test"] == pytest.approx(0.15, abs=0.02)
    # phân tầng theo miền: real_world của từng lớp cũng chia gần 70/15/15
    rw = core[core.domain == "real_world"].groupby("label")["split"].value_counts().unstack(fill_value=0)
    assert rw["test"].between(2, 4).all()


def test_cross_label_pairs_follow_the_review():
    df = make_split(_manifest(), _links(), SplitConfig(seed=0), review=_review()).set_index("path")
    a, b = CLASSES[0], CLASSES[1]
    for p in (f"{a}/default/5.png", f"{b}/default/5.png"):
        assert df.loc[p, "split"] == EXCLUDED and df.loc[p, "reason"] == "label_conflict"
    for p in (f"{a}/default/6.png", f"{b}/default/6.png"):
        assert df.loc[p, "split"] in ("train", "val", "test")
    assert df.loc[f"{a}/default/6.png", "split"] == df.loc[f"{b}/default/6.png", "split"]  # vẫn chung cụm
    for p in (f"{a}/default/7.png", f"{b}/default/7.png"):
        assert df.loc[p, "split"] == EXCLUDED and df.loc[p, "reason"] == "label_conflict_unreviewed"


def test_without_review_every_cross_label_pair_is_excluded():
    df = make_split(_manifest(), _links(), SplitConfig(seed=0)).set_index("path")
    a, b = CLASSES[0], CLASSES[1]
    for k in (5, 6, 7):
        for c in (a, b):
            assert df.loc[f"{c}/default/{k}.png", "reason"] == "label_conflict_unreviewed"


def test_review_is_ignored_when_a_label_changed():
    m = _manifest()
    a, b, c = CLASSES[0], CLASSES[1], CLASSES[2]
    m.loc[m.path == f"{a}/default/6.png", "label"] = c
    cross = review_cross_label(_links(), m.set_index("path")["label"], _review()).set_index("path_a")
    assert cross.loc[f"{a}/default/6.png", "status"] == "label_changed"
    assert cross.loc[f"{a}/default/6.png", "verdict"] == ""
    df = make_split(m, _links(), SplitConfig(seed=0), review=_review()).set_index("path")
    assert df.loc[f"{b}/default/6.png", "reason"] == "label_conflict_unreviewed"


def test_review_validation_and_stale_rows():
    labels = _manifest().set_index("path")["label"]
    bad = _review().assign(verdict=["conflict", "maybe"])
    with pytest.raises(ValueError):
        review_cross_label(_links(), labels, bad)
    dup = pd.concat([_review(), _review().iloc[[0]].rename(columns={"path_a": "path_b", "path_b": "path_a",
                                                                       "label_a": "label_b", "label_b": "label_a"})])
    with pytest.raises(ValueError):
        review_cross_label(_links(), labels, dup)
    a, b = CLASSES[0], CLASSES[1]
    extra = pd.concat([_review(), pd.DataFrame([(f"{a}/default/9.png", f"{b}/default/9.png", a, b, "ok", "")],
                                               columns=_review().columns)])
    cross = review_cross_label(_links(), labels, extra)
    assert (cross["status"] == "reviewed").sum() == 2
    stale = stale_review_rows(cross, extra)
    assert stale[["path_a", "path_b"]].values.tolist() == [[f"{a}/default/9.png", f"{b}/default/9.png"]]


def test_load_review(tmp_path):
    assert load_review(tmp_path / "missing.csv") is None
    good = tmp_path / "review.csv"
    _review().to_csv(good, index=False)
    assert len(load_review(good)) == 2
    bad = tmp_path / "bad.csv"
    _review().assign(verdict="maybe").to_csv(bad, index=False)
    with pytest.raises(ValueError):
        load_review(bad)


def test_extras_follow_their_cluster():
    df = make_split(_manifest(), _links(), SplitConfig(seed=0), review=_review()).set_index("path")
    a = CLASSES[0]
    extra, core = df.loc[f"{a}/external/0.png"], df.loc[f"{a}/default/0.png"]
    if core["split"] == "train":
        assert extra["split"] == "train"
    else:
        assert extra["split"] == EXCLUDED and extra["reason"] == "near_duplicate_of_eval"
    others = df[(df.split_policy == "train_only") & (df.index != f"{a}/external/0.png")]
    assert (others["split"] == "train").all()


def test_extra_excluded_when_its_cluster_goes_to_eval():
    # Cụm lớn được xét trước và vào tập có chỉ tiêu lớn nhất; đặt chỉ tiêu val/test lớn hơn train để cụm
    # của lớp a rơi vào val/test, khi đó ảnh train-only cùng cụm phải bị loại.
    a = CLASSES[0]
    df = make_split(_manifest(), _links(), SplitConfig(ratios=(0.2, 0.4, 0.4), seed=0)).set_index("path")
    assert df.loc[f"{a}/default/0.png", "split"] in ("val", "test")
    assert df.loc[f"{a}/external/0.png", "split"] == EXCLUDED
    assert df.loc[f"{a}/external/0.png", "reason"] == "near_duplicate_of_eval"


def test_deterministic_per_seed():
    m, links = _manifest(), _links()
    s0 = make_split(m, links, SplitConfig(seed=1))["split"]
    assert s0.equals(make_split(m, links, SplitConfig(seed=1))["split"])
    assert not s0.equals(make_split(m, links, SplitConfig(seed=2))["split"])


def test_check_split_rejects_leaks():
    df = make_split(_manifest(), _links(), SplitConfig(seed=0))
    bad = df.copy()
    i = bad.index[bad.split_policy == "train_only"][0]
    bad.loc[i, "split"] = "test"
    with pytest.raises(ValueError):
        check_split(bad)
    bad = df.copy()
    a = CLASSES[0]
    members = bad.index[bad.path.isin([f"{a}/default/0.png", f"{a}/default/1.png"])]
    bad.loc[members, "split"] = ["train", "val"]
    with pytest.raises(ValueError):
        check_split(bad)


def test_unknown_link_path_raises():
    links = pd.DataFrame([("nope.png", f"{CLASSES[0]}/default/0.png", "pixel")],
                         columns=["path_a", "path_b", "evidence"])
    with pytest.raises(ValueError):
        make_split(_manifest(), links)
