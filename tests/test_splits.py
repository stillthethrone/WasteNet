import pandas as pd
import pytest

from wastenet.classes import CLASSES
from wastenet.data.splits import EXCLUDED, SplitConfig, check_split, make_split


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
        # cùng ảnh gốc nhưng khác nhãn
        (f"{a}/default/5.png", f"{b}/default/5.png", "pixel"),
    ]
    return pd.DataFrame(rows, columns=["path_a", "path_b", "evidence"])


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


def test_label_conflict_excluded_and_extras_follow_their_cluster():
    df = make_split(_manifest(), _links(), SplitConfig(seed=0)).set_index("path")
    a, b = CLASSES[0], CLASSES[1]
    assert df.loc[f"{a}/default/5.png", "reason"] == "label_conflict"
    assert df.loc[f"{b}/default/5.png", "split"] == EXCLUDED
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
