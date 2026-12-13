"""Chia train/val/test theo cụm ảnh trùng, phân tầng theo (lớp × miền).

Chính sách (giải thích trong data/README.md):

1. Gom cụm: các ảnh nối với nhau trong dup_links.csv (trực tiếp hoặc bắc cầu) tạo thành một cụm.
   Cả cụm luôn nằm chung một tập, vì `group_id` của dataset không gom được ảnh trùng nào.
2. Cặp nối khác nhãn: mọi cặp trong dup_links.csv có hai nhãn khác nhau (dù nối bằng NCC hay CNN) phải
   được xem tay, kết luận ghi ở data/splits/cross_label_review.csv. Không quyết định tự động được, vì
   khớp điểm ảnh trên sản phẩm trơn (cốc trắng, lọ thủy tinh) vẫn cao giữa hai ảnh khác nhau.
   * verdict = conflict: cùng một ảnh (hoặc cùng một vật thể, cùng khuôn ảnh) nhưng mang hai nhãn, nên ít
     nhất một nhãn sai. Cả hai ảnh bị loại khỏi mọi tập (reason = label_conflict).
   * verdict = ok: hai vật thể khác nhau, chỉ trông giống nhau. Giữ cả hai (vẫn chung cụm).
   Cặp chưa được xem, hoặc nhãn trong manifest đã khác với lúc xem, bị loại cho chắc chắn
   (reason = label_conflict_unreviewed).
3. Chỉ ảnh core (split_policy = any: miền default, real_world) được vào val/test. Cụm có ảnh core được
   gán nguyên cụm bằng thuật toán tham lam: xét cụm lớn trước (cùng cỡ thì theo thứ tự ngẫu nhiên từ
   seed), đặt vào tập mà sau khi thêm, tỉ lệ đã lấp đầy chỉ tiêu (70/15/15 của từng tầng lớp × miền mà
   cụm chạm tới) là nhỏ nhất.
4. Ảnh train-only (external, stylized, worn, restored) vào train, trừ khi cùng cụm với ảnh core đã vào
   val/test: khi đó bị loại (reason = near_duplicate_of_eval) để không rò rỉ.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..classes import CLASSES
from .dedup import connected_components

SPLITS = ("train", "val", "test")
EXCLUDED = "excluded"
MANIFEST_COLUMNS = ("path", "label", "domain", "split_policy", "source")
LINK_COLUMNS = ("path_a", "path_b", "evidence")
REVIEW_COLUMNS = ("path_a", "path_b", "label_a", "label_b", "verdict")
VERDICTS = ("conflict", "ok")


@dataclass(frozen=True)
class SplitConfig:
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    seed: int = 42

    def __post_init__(self):
        if len(self.ratios) != 3 or min(self.ratios) <= 0 or abs(sum(self.ratios) - 1) > 1e-6:
            raise ValueError(f"ratios phải gồm 3 số dương có tổng bằng 1, nhận {self.ratios}")


def _check_columns(df: pd.DataFrame, cols: tuple[str, ...], name: str) -> None:
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{name} thiếu cột {sorted(missing)}")


def _oriented(df: pd.DataFrame, with_labels: bool) -> pd.DataFrame:
    """Đưa mỗi cặp về thứ tự cố định (path_a < path_b) để so khớp không phụ thuộc chiều của cặp."""
    out = df.copy()
    swap = out["path_a"].to_numpy() > out["path_b"].to_numpy()
    cols = [("path_a", "path_b")] + ([("label_a", "label_b")] if with_labels else [])
    for x, y in cols:
        a, b = out[x].to_numpy(copy=True), out[y].to_numpy(copy=True)
        out[x], out[y] = np.where(swap, b, a), np.where(swap, a, b)
    return out


def _validated_review(review: pd.DataFrame) -> pd.DataFrame:
    _check_columns(review, REVIEW_COLUMNS, "review")
    rv = review.copy()
    for c in REVIEW_COLUMNS:
        rv[c] = rv[c].astype(str).str.strip()
    bad = sorted(set(rv["verdict"]) - set(VERDICTS))
    if bad:
        raise ValueError(f"review có verdict lạ {bad}; chỉ được dùng {list(VERDICTS)}")
    rv = _oriented(rv, with_labels=True)
    dup = rv.duplicated(["path_a", "path_b"])
    if dup.any():
        raise ValueError(f"review có {int(dup.sum())} cặp lặp lại, ví dụ "
                         f"{rv.loc[dup, ['path_a', 'path_b']].to_numpy()[:2].tolist()}")
    return rv[[c for c in rv.columns if c in (*REVIEW_COLUMNS, "note")]].reset_index(drop=True)


def load_review(path: str | Path) -> pd.DataFrame | None:
    """Đọc file kết luận xem tay (cột REVIEW_COLUMNS, có thể thêm note); None nếu chưa có file.

    Kiểm tra định dạng ngay khi đọc (cột, verdict, cặp lặp lại) để lỗi lộ ra trước các bước tốn thời gian.
    """
    path = Path(path)
    if not path.exists():
        return None
    review = pd.read_csv(path, keep_default_na=False)
    _validated_review(review)
    return review


def review_cross_label(links: pd.DataFrame, labels: pd.Series, review: pd.DataFrame | None = None) -> pd.DataFrame:
    """Các cặp nối khác nhãn, kèm kết luận xem tay nếu có.

    labels: nhãn hiện tại theo đường dẫn (lấy từ manifest). review: bảng có các cột REVIEW_COLUMNS, có thể
    thêm cột note. Trả về một dòng cho mỗi cặp (path_a < path_b) với cột verdict (conflict, ok, hoặc rỗng)
    và status: reviewed, unreviewed, hoặc label_changed (nhãn hiện tại khác nhãn lúc xem, nên kết luận cũ
    không dùng được nữa).
    """
    _check_columns(links, LINK_COLUMNS, "links")
    cross = pd.DataFrame({
        "path_a": links["path_a"].to_numpy(), "path_b": links["path_b"].to_numpy(),
        "evidence": links["evidence"].to_numpy(),
        "label_a": labels.reindex(links["path_a"]).to_numpy(),
        "label_b": labels.reindex(links["path_b"]).to_numpy(),
    })
    cross = _oriented(cross[cross["label_a"] != cross["label_b"]], with_labels=True)
    cross = cross.drop_duplicates(["path_a", "path_b"]).reset_index(drop=True)
    if review is None or review.empty:
        return cross.assign(verdict="", status="unreviewed")
    rv = _validated_review(review)
    m = cross.merge(rv, on=["path_a", "path_b"], how="left", suffixes=("", "_review"))
    seen = m["verdict"].notna().to_numpy()
    same = seen & (m["label_a"] == m["label_a_review"]).to_numpy() & (m["label_b"] == m["label_b_review"]).to_numpy()
    m["status"] = np.select([same, seen], ["reviewed", "label_changed"], "unreviewed")
    m["verdict"] = m["verdict"].where(same, "")
    if "note" in m:
        m["note"] = m["note"].fillna("")
    return m.drop(columns=["label_a_review", "label_b_review"])


def stale_review_rows(cross: pd.DataFrame, review: pd.DataFrame | None) -> pd.DataFrame:
    """Các dòng của review không còn ứng với cặp nối khác nhãn nào (dữ liệu hoặc quy tắc nối đã đổi)."""
    if review is None or review.empty:
        return pd.DataFrame(columns=list(REVIEW_COLUMNS))
    rv = _validated_review(review)
    current = pd.MultiIndex.from_frame(cross[["path_a", "path_b"]])
    return rv[~pd.MultiIndex.from_frame(rv[["path_a", "path_b"]]).isin(current)].reset_index(drop=True)


def make_split(manifest: pd.DataFrame, links: pd.DataFrame, cfg: SplitConfig = SplitConfig(),
               review: pd.DataFrame | None = None) -> pd.DataFrame:
    """Trả về bảng (path, label, domain, split_policy, source, cluster, cluster_size, split, reason).

    review: kết luận xem tay cho các cặp nối khác nhãn (xem review_cross_label). None = chưa xem cặp nào,
    khi đó mọi cặp nối khác nhãn đều bị loại.
    """
    _check_columns(manifest, MANIFEST_COLUMNS, "manifest")
    _check_columns(links, LINK_COLUMNS, "links")
    df = manifest[list(MANIFEST_COLUMNS)].reset_index(drop=True).copy()
    if df["path"].duplicated().any():
        raise ValueError("manifest có đường dẫn lặp lại")
    idx = pd.Series(np.arange(len(df)), index=df["path"])
    unknown = sorted((set(links["path_a"]) | set(links["path_b"])) - set(idx.index))
    if unknown:
        raise ValueError(f"{len(unknown)} ảnh trong links không có trong manifest, ví dụ {unknown[:3]}")

    roots = connected_components(len(df), idx[links["path_a"]].to_numpy(), idx[links["path_b"]].to_numpy())
    df["cluster"] = [f"g{r:05d}" for r in roots]
    df["cluster_size"] = df.groupby("cluster")["path"].transform("size")
    df["split"] = ""
    df["reason"] = ""

    # 2. Cặp nối khác nhãn (theo nhãn hiện tại của manifest), quyết định theo kết luận xem tay
    cross = review_cross_label(links, df.set_index("path")["label"], review)
    pending = cross[cross["status"] != "reviewed"]
    conflict = cross[cross["verdict"] == "conflict"]
    for rows, reason in ((pending, "label_conflict_unreviewed"), (conflict, "label_conflict")):
        bad = df["path"].isin(set(rows["path_a"]) | set(rows["path_b"]))
        df.loc[bad, ["split", "reason"]] = [EXCLUDED, reason]

    # 3. Gán cụm có ảnh core
    core = df.index[(df["split_policy"] == "any") & (df["split"] == "")]
    strata, _ = pd.factorize(df.loc[core, "label"] + "|" + df.loc[core, "domain"])
    target = np.bincount(strata)[:, None] * np.asarray(cfg.ratios)[None, :]
    filled = np.zeros_like(target)
    clusters, cl_names = pd.factorize(df.loc[core, "cluster"])
    members = pd.Series(np.arange(len(core))).groupby(clusters).agg(list)
    sizes = np.bincount(clusters)
    tie = np.random.default_rng(cfg.seed).permutation(len(cl_names))
    choice = np.empty(len(cl_names), dtype=np.int64)
    for c in np.lexsort((tie, -sizes)):
        st, cnt = np.unique(strata[members[c]], return_counts=True)
        after = (filled[st] + cnt[:, None]) / target[st]
        k = int(np.argmin((after * cnt[:, None]).sum(0)))
        choice[c] = k
        filled[st, k] += cnt
    df.loc[core, "split"] = np.asarray(SPLITS)[choice[clusters]]

    # 4. Ảnh train-only
    eval_clusters = set(df.loc[core, "cluster"][df.loc[core, "split"].isin(["val", "test"])])
    extra = (df["split_policy"] != "any") & (df["split"] == "")
    leak = extra & df["cluster"].isin(eval_clusters)
    df.loc[leak, ["split", "reason"]] = [EXCLUDED, "near_duplicate_of_eval"]
    df.loc[extra & ~leak, "split"] = "train"
    check_split(df)
    return df


def check_split(df: pd.DataFrame) -> None:
    """Các bất biến của một file chia dữ liệu. Sai thì raise ValueError."""
    _check_columns(df, ("path", "label", "split", "split_policy", "cluster"), "split")
    bad = sorted(set(df["split"]) - set(SPLITS) - {EXCLUDED})
    if bad:
        raise ValueError(f"giá trị split lạ: {bad}")
    used = df[df["split"] != EXCLUDED]
    spans = used.groupby("cluster")["split"].nunique()
    if (spans > 1).any():
        raise ValueError(f"{int((spans > 1).sum())} cụm ảnh trùng nằm ở nhiều tập, ví dụ {spans[spans > 1].index[:3].tolist()}")
    leak = used[(used["split_policy"] != "any") & used["split"].isin(["val", "test"])]
    if len(leak):
        raise ValueError(f"{len(leak)} ảnh train-only nằm trong val/test")
    if df["path"].duplicated().any():
        raise ValueError("đường dẫn lặp lại trong split")
    for s in SPLITS:
        missing = sorted(set(CLASSES) - set(used.loc[used["split"] == s, "label"]))
        if missing:
            raise ValueError(f"tập {s} thiếu lớp {missing}")


def residual_pairs(df: pd.DataFrame, candidates: pd.DataFrame, min_ncc: float = 0.95, min_ncc_cos: float = 0.85,
                   min_cos: float = 0.92) -> pd.DataFrame:
    """Các cặp nghi trùng KHÔNG được nối nhưng nằm ở hai tập khác nhau (để báo cáo minh bạch)."""
    split = df.set_index("path")["split"]
    c = candidates[~candidates["link"].astype(bool)].copy()
    ncc = c["ncc"].fillna(-1)
    c = c[((ncc >= min_ncc) & (c["cos"] >= min_ncc_cos)) | (c["cos"] >= min_cos)]
    c["split_a"] = split.reindex(c["path_a"]).to_numpy()
    c["split_b"] = split.reindex(c["path_b"]).to_numpy()
    used = c["split_a"].isin(SPLITS) & c["split_b"].isin(SPLITS)
    return c[used & (c["split_a"] != c["split_b"])].reset_index(drop=True)


def summarize(df: pd.DataFrame) -> dict:
    used = df[df["split"] != EXCLUDED]
    per_class = pd.crosstab(used["label"], used["split"]).reindex(index=list(CLASSES), columns=list(SPLITS),
                                                                   fill_value=0)
    core = used[used["split_policy"] == "any"]
    core_class = pd.crosstab(core["label"], core["split"]).reindex(index=list(CLASSES), columns=list(SPLITS),
                                                                    fill_value=0)
    ratio = core_class.div(core_class.sum(1), axis=0)
    return {
        "images": int(len(df)),
        "split_counts": {s: int((df["split"] == s).sum()) for s in (*SPLITS, EXCLUDED)},
        "excluded_reasons": {k: int(v) for k, v in df.loc[df["split"] == EXCLUDED, "reason"].value_counts().items()},
        "core_split_counts": {s: int((core["split"] == s).sum()) for s in SPLITS},
        "per_domain": {d: {s: int(v) for s, v in g["split"].value_counts().items()}
                       for d, g in used.groupby("domain")},
        "per_class": {c: {s: int(per_class.loc[c, s]) for s in SPLITS} for c in CLASSES},
        "core_ratio_range": {s: [round(float(ratio[s].min()), 4), round(float(ratio[s].max()), 4)] for s in SPLITS},
        "min_eval_per_class": {s: int(core_class[s].min()) for s in ("val", "test")},
        "clusters": int(df["cluster"].nunique()),
        "multi_image_clusters": int((df.groupby("cluster").size() > 1).sum()),
    }
