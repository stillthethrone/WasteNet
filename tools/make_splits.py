"""Tạo data/splits/split.csv từ manifest, danh sách cặp ảnh trùng (do tools/audit_data.py sinh ra) và kết luận
xem tay cho các cặp nối khác nhãn (data/splits/cross_label_review.csv).

Chính sách chia: xem wastenet.data.splits và data/README.md.

Chạy:  python tools/make_splits.py --root data/raw/waste30-clean
Kết quả: <out>/split.csv, split_summary.json, SPLIT.md (và residual_pairs.csv nếu có file ứng viên).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from wastenet.classes import CLASSES
from wastenet.data.splits import (
    EXCLUDED,
    SPLITS,
    SplitConfig,
    load_review,
    make_split,
    residual_pairs,
    review_cross_label,
    stale_review_rows,
    summarize,
)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def render_md(df: pd.DataFrame, s: dict) -> str:
    used = df[df["split"] != EXCLUDED]
    core = used[used["split_policy"] == "any"]
    t = pd.crosstab(core["label"], core["split"]).reindex(index=list(CLASSES), columns=list(SPLITS), fill_value=0)
    extra = used[used["split_policy"] != "any"].groupby("label").size().reindex(list(CLASSES), fill_value=0)
    lines = [
        "# Chia dữ liệu train/val/test",
        "",
        f"Sinh bởi `tools/make_splits.py` (seed {s['seed']}, tỉ lệ {s['ratios']}). "
        f"split.csv MD5 `{s['split_md5']}`; manifest MD5 `{s['manifest_md5']}`; dup_links MD5 `{s['links_md5']}`; "
        + (f"cross_label_review MD5 `{s['review_md5']}`." if s["review_md5"] else "chưa có cross_label_review.csv."),
        "",
        "| tập | số ảnh |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in s["split_counts"].items()],
        "",
        "Ảnh bị loại: " + (", ".join(f"{k}: {v}" for k, v in s["excluded_reasons"].items()) or "không có") + ".",
        f"Cụm ảnh trùng (>= 2 ảnh): {s['multi_image_clusters']}.",
        f"Cặp nối khác nhãn: {s['cross_label']['pairs']} (xem tay: {s['cross_label']['conflict']} conflict, "
        f"{s['cross_label']['ok']} ok; chưa xem hoặc nhãn đã đổi: {s['cross_label']['pending']}; dòng review không "
        f"còn dùng: {s['cross_label']['stale_review_rows']}). Kết luận ở `cross_label_review.csv`.",
    ]
    if "residual_cross_split_pairs" in s:
        lines.append(f"Cặp nghi trùng nhưng không đủ bằng chứng để nối, nằm ở hai tập khác nhau: "
                     f"{s['residual_cross_split_pairs']} (xem `residual_pairs.csv`).")
    lines += ["", "## Ảnh core (default + real_world) theo lớp, và ảnh train-only đưa vào train", "",
              "| lớp | train | val | test | % test | train-only |", "|---|---|---|---|---|---|"]
    for c in CLASSES:
        n = t.loc[c].sum()
        lines.append(f"| {c} | {t.loc[c, 'train']} | {t.loc[c, 'val']} | {t.loc[c, 'test']} | "
                     f"{100 * t.loc[c, 'test'] / n:.1f} | {extra[c]} |")
    lines.append(f"| **tổng** | {t['train'].sum()} | {t['val'].sum()} | {t['test'].sum()} | "
                 f"{100 * t['test'].sum() / t.values.sum():.1f} | {extra.sum()} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw/waste30-clean"))
    ap.add_argument("--links", type=Path, default=Path("data/splits/dup_links.csv"))
    ap.add_argument("--review", type=Path, default=Path("data/splits/cross_label_review.csv"),
                    help="kết luận xem tay cho các cặp nối khác nhãn (thiếu file: mọi cặp như vậy bị loại)")
    ap.add_argument("--candidates", type=Path, default=Path("reports/data_audit/pair_candidates.csv"),
                    help="(tuỳ chọn) để báo cáo cặp nghi trùng còn nằm ở hai tập khác nhau")
    ap.add_argument("--out", type=Path, default=Path("data/splits"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    args = ap.parse_args()

    manifest = pd.read_csv(args.root / "manifest.csv", keep_default_na=False)
    links = pd.read_csv(args.links, keep_default_na=False)
    review = load_review(args.review)
    if review is None:
        print(f"CẢNH BÁO: không có {args.review}; mọi cặp nối khác nhãn sẽ bị loại khỏi mọi tập")
    df = make_split(manifest, links, SplitConfig(tuple(args.ratios), args.seed), review)
    cross = review_cross_label(links, manifest.set_index("path")["label"], review)
    stale = stale_review_rows(cross, review)
    pending = cross[cross["status"] != "reviewed"]
    if len(pending):
        print(f"CẢNH BÁO: {len(pending)} cặp nối khác nhãn chưa được xem (đã loại cả hai ảnh), ví dụ:")
        print(pending[["path_a", "path_b", "label_a", "label_b", "evidence", "status"]].head(10).to_string(index=False))
    if len(stale):
        print(f"CẢNH BÁO: {len(stale)} dòng trong {args.review} không còn ứng với cặp nối nào")

    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / "split.csv"
    # Luôn xuống dòng bằng LF: mặc định của pandas là os.linesep (CRLF trên Windows), làm MD5 khác theo máy.
    df.to_csv(out_csv, index=False, lineterminator="\n")
    summary = {"seed": args.seed, "ratios": list(args.ratios), "manifest_md5": md5(args.root / "manifest.csv"),
               "links_md5": md5(args.links), "review_md5": md5(args.review) if review is not None else None,
               "split_md5": md5(out_csv), **summarize(df),
               "cross_label": {"pairs": len(cross), "conflict": int((cross["verdict"] == "conflict").sum()),
                               "ok": int((cross["verdict"] == "ok").sum()), "pending": len(pending),
                               "stale_review_rows": len(stale)}}
    if args.candidates.exists():
        res = residual_pairs(df, pd.read_csv(args.candidates))
        res.to_csv(args.out / "residual_pairs.csv", index=False)
        summary["residual_cross_split_pairs"] = len(res)
    (args.out / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (args.out / "SPLIT.md").write_text(render_md(df, summary), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("split_counts", "excluded_reasons", "core_ratio_range",
                                               "min_eval_per_class", "split_md5")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
