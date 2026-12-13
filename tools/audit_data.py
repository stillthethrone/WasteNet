"""Kiểm tra toàn diện bộ dữ liệu Waste-30 Clean trước khi train.

Các bước:
  1. manifest.csv: cột, giá trị hợp lệ, đường dẫn, khớp với README và report/class_counts.csv.
  2. Từng ảnh: đọc được không, định dạng, chế độ màu, kích thước, kênh trong suốt, ảnh gần như trơn.
  3. Trùng lặp: trùng byte, trùng điểm ảnh; gần trùng theo pHash, cosine đặc trưng ResNet-50 và khớp
     điểm ảnh NCC (đều xét ảnh lật ngang, xem wastenet.data.dedup); gom cụm và đối chiếu với group_id.
     Danh sách cặp trùng được ghi ra data/splits/dup_links.csv cho tools/make_splits.py. Các cặp nối
     khác nhãn được liệt kê kèm kết luận xem tay hiện có (data/splits/cross_label_review.csv).
  4. Nhãn: ảnh bị đổi nhãn so với thư mục gốc; linear probe out-of-fold trên đặc trưng ResNet-50
     (ImageNet) để tìm ảnh có nhãn đáng ngờ.
  5. Phân bố lớp và cỡ val/test dự kiến; giấy phép.
Kết quả: <out>/REPORT.md, summary.json, các file CSV chi tiết và ảnh ghép trong <out>/sheets/.

Chạy:  python tools/audit_data.py --root data/raw/waste30-clean --out reports/data_audit
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from wastenet.classes import CLASSES, CORE_DOMAINS, EXTRA_DOMAINS
from wastenet.data.dedup import (
    BG_NCC_RANKS,
    BG_RANK,
    LINK_NCC,
    LINK_RULE,
    connected_components,
    decide_links,
    flip_cos,
    flip_phash,
    hamming_pairs,
    hash_array,
    knn_pairs,
    ncc_scores,
    neighbors,
    phash_int,
)
from wastenet.data.io import has_transparency, load_image, to_rgb
from wastenet.data.splits import load_review, review_cross_label, stale_review_rows
from wastenet.utils import md_table

REQUIRED_COLUMNS = ["path", "label", "domain", "group_id", "split_policy", "source", "license_note"]
RATIOS = (0.70, 0.15, 0.15)
# Đổi model hoặc tiền xử lý của bước trích đặc trưng thì phải đổi nhãn này để cache cũ không bị dùng nhầm.
EMBED_TAG = "resnet50/IMAGENET1K_V2/resize256-center224/l2norm/orig+hflip"


# ----------------------------------------------------------------------------- 1. manifest
def check_manifest(root: Path, df: pd.DataFrame) -> tuple[list[dict], dict]:
    issues: list[dict] = []

    def add(level, check, msg, n=None):
        issues.append({"level": level, "check": check, "message": msg, "count": n})

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        add("ERROR", "columns", f"Thiếu cột {missing_cols}")
    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    if extra_cols:
        add("INFO", "columns", f"Cột không có trong README: {extra_cols} "
            f"(giá trị: {', '.join(f'{c}={sorted(df[c].astype(str).unique())[:3]}' for c in extra_cols)})")
    for c in ["path", "label", "domain", "group_id", "split_policy", "source"]:
        n = int(df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum())
        if n:
            add("ERROR", "empty", f"Cột {c} có {n} ô trống", n)
    n = int(df["path"].duplicated().sum())
    add("ERROR" if n else "OK", "unique_path", f"{n} đường dẫn lặp lại", n)

    bad_label = sorted(set(df["label"]) - set(CLASSES))
    add("ERROR" if bad_label else "OK", "label_set",
        f"Nhãn ngoài danh sách 30 lớp: {bad_label}" if bad_label else "Đủ và đúng 30 lớp")
    missing_label = sorted(set(CLASSES) - set(df["label"]))
    if missing_label:
        add("ERROR", "label_set", f"Thiếu lớp: {missing_label}")
    bad_dom = sorted(set(df["domain"]) - set(CORE_DOMAINS + EXTRA_DOMAINS))
    add("ERROR" if bad_dom else "OK", "domain_set", f"Miền lạ: {bad_dom}" if bad_dom else "6 miền hợp lệ")
    expect_policy = np.where(df["domain"].isin(CORE_DOMAINS), "any", "train_only")
    n = int((df["split_policy"] != expect_policy).sum())
    add("ERROR" if n else "OK", "split_policy",
        f"{n} dòng có split_policy không khớp miền (core phải là any, còn lại train_only)", n)

    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*")
               if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
               and not p.relative_to(root).as_posix().startswith("report/")}
    in_manifest = set(df["path"])
    missing = sorted(in_manifest - on_disk)
    orphans = sorted(on_disk - in_manifest)
    add("ERROR" if missing else "OK", "files_exist", f"{len(missing)} file trong manifest không có trên đĩa"
        + (f": {missing[:5]}" if missing else ""), len(missing))
    add("WARN" if orphans else "OK", "orphans", f"{len(orphans)} ảnh trên đĩa không có trong manifest"
        + (f": {orphans[:5]}" if orphans else ""), len(orphans))

    # Thư mục lớp trong đường dẫn so với nhãn (khác nhau = đã đổi nhãn)
    parts = df["path"].str.split("/")
    folder_label = np.where(parts.str[0].isin(["alistairking", "external"]), parts.str[1], df["label"])
    relabel = df[folder_label != df["label"]]
    add("INFO", "relabel", f"{len(relabel)} ảnh có nhãn khác thư mục gốc (đã đổi nhãn)", len(relabel))
    folder_dom = np.where(parts.str[0] == "alistairking", parts.str[2], "")
    ak = (parts.str[0] == "alistairking") & df["domain"].isin(CORE_DOMAINS)
    n = int((ak & (folder_dom != df["domain"])).sum())
    add("ERROR" if n else "OK", "domain_folder", f"{n} ảnh core có miền khác thư mục default/real_world", n)

    # group_id
    g = df.groupby("group_id")
    multi_label = g["label"].nunique()
    n = int((multi_label > 1).sum())
    add("ERROR" if n else "OK", "group_label", f"{n} nhóm ảnh trùng chứa nhiều nhãn khác nhau", n)
    multi_dom = g["domain"].nunique()
    sizes = g.size()
    add("INFO", "group_size", f"{len(sizes)} nhóm; kích thước: "
        + ", ".join(f"{k} ảnh: {v} nhóm" for k, v in sorted(Counter(sizes).items())))
    add("INFO", "group_domain", f"{int((multi_dom > 1).sum())} nhóm trải trên nhiều miền")
    mix = g["split_policy"].nunique()
    add("INFO", "group_mix", f"{int((mix > 1).sum())} nhóm có cả ảnh core lẫn ảnh train-only "
        "(nếu nhóm rơi vào val/test thì ảnh train-only của nhóm phải bỏ)")

    # Giấy phép
    extra = df[df["split_policy"] == "train_only"]
    no_lic = extra[(extra["license_note"].fillna("").str.strip() == "")
                   & ~extra["source"].str.startswith("alistairking")]
    add("WARN" if len(no_lic) else "OK", "license", f"{len(no_lic)} ảnh ngoài alistairking thiếu license_note",
        len(no_lic))

    # Đối chiếu với report/class_counts.csv
    stats: dict = {}
    cc_path = root / "report" / "class_counts.csv"
    if cc_path.exists():
        cc = pd.read_csv(cc_path).set_index("label")
        mine = pd.crosstab(df["label"], df["domain"])
        diffs = []
        for lab in cc.index:
            for dom in [d for d in CORE_DOMAINS + EXTRA_DOMAINS if d in cc.columns]:
                a = int(cc.loc[lab, dom])
                b = int(mine.loc[lab, dom]) if (lab in mine.index and dom in mine.columns) else 0
                if a != b:
                    diffs.append((lab, dom, a, b))
        add("ERROR" if diffs else "OK", "class_counts",
            "Số ảnh theo lớp × miền khớp report/class_counts.csv" if not diffs
            else f"{len(diffs)} ô lệch so với report/class_counts.csv: {diffs[:5]}", len(diffs))
    stats["relabel_pairs"] = Counter(zip(folder_label[folder_label != df["label"]],
                                         relabel["label"], strict=True)).most_common()
    return issues, stats


# ----------------------------------------------------------------------------- 2. từng ảnh
def _icc_description(icc: bytes) -> str:
    try:
        from PIL import ImageCms

        return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    except Exception:  # noqa: BLE001 - profile hỏng chỉ là thông tin, không phải lỗi đọc ảnh
        return "?"


def scan_one(args: tuple[str, str]) -> dict:
    root, rel = args
    path = Path(root) / rel
    rec: dict = {"path": rel}
    try:
        data = path.read_bytes()
        rec["bytes"] = len(data)
        rec["md5"] = hashlib.md5(data).hexdigest()
        rec["magic"] = ("png" if data[:8] == b"\x89PNG\r\n\x1a\n" else
                        "jpeg" if data[:3] == b"\xff\xd8\xff" else data[:4].hex())
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with Image.open(path) as im:
                rec["format"] = im.format
                rec["mode"] = im.mode
                rec["width"], rec["height"] = im.size
                rec["n_frames"] = getattr(im, "n_frames", 1)
                icc = im.info.get("icc_profile")
                rec["icc"] = bool(icc)
                rec["icc_desc"] = _icc_description(icc) if icc else ""
                rec["exif_orientation"] = int(im.getexif().get(0x0112, 1) or 1)
                im.load()
                rec["transparent"] = has_transparency(im)
                if rec["transparent"]:
                    alpha = np.asarray(im.convert("RGBA"))[..., 3]
                    rec["alpha_frac"] = float((alpha < 250).mean())
                else:
                    rec["alpha_frac"] = 0.0
                rgb = to_rgb(ImageOps.exif_transpose(im))
            rec["warnings"] = "; ".join(sorted({str(x.message)[:80] for x in w}))
        arr = np.asarray(rgb)
        rec["pix_md5"] = hashlib.md5(arr.tobytes() + str(arr.shape).encode()).hexdigest()
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)
        rec["gray_mean"] = float(gray.mean())
        rec["gray_std"] = float(gray.std())
        rec["phash"] = f"{phash_int(rgb):016x}"
        rec["phash_flip"] = f"{phash_int(ImageOps.mirror(rgb)):016x}"
        rec["error"] = ""
    except Exception as e:  # noqa: BLE001 - ghi nhận mọi lỗi đọc ảnh
        rec["error"] = repr(e)[:200]
    return rec


def scan_images(root: Path, paths: list[str], workers: int) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(scan_one, [(str(root), p) for p in paths], chunksize=64))
    return pd.DataFrame(recs)


# ----------------------------------------------------------------------------- 3. trùng lặp
def describe_pairs(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        return pairs.assign(path_a=[], path_b=[])
    a, b = df.iloc[pairs["i"]].reset_index(drop=True), df.iloc[pairs["j"]].reset_index(drop=True)
    out = pairs.reset_index(drop=True).copy()
    out["path_a"], out["path_b"] = a["path"], b["path"]
    out["label_a"], out["label_b"] = a["label"], b["label"]
    out["domain_a"], out["domain_b"] = a["domain"], b["domain"]
    out["group_a"], out["group_b"] = a["group_id"], b["group_id"]
    out["same_group"] = out["group_a"] == out["group_b"]
    out["same_label"] = out["label_a"] == out["label_b"]
    core_a, core_b = a["split_policy"] == "any", b["split_policy"] == "any"
    out["kind"] = np.select([core_a & core_b, core_a ^ core_b], ["core-core", "core-extra"], "extra-extra")
    return out


def exact_groups(df: pd.DataFrame, key: str) -> pd.DataFrame:
    dup = df[df.duplicated(key, keep=False)].sort_values(key)
    return dup[[key, "path", "label", "domain", "group_id"]]


# ----------------------------------------------------------------------------- 4. đặc trưng CNN
class _EmbedDataset:
    """Ở cấp module để DataLoader nhiều worker (spawn trên macOS) pickle được."""

    def __init__(self, root: Path, paths: list[str]):
        from wastenet.data.transforms import build_eval_transform

        self.root, self.paths = root, paths
        self.tf = build_eval_transform(224, 256)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        im = load_image(self.root / self.paths[i])
        return self.tf(im), self.tf(ImageOps.mirror(im))


def embed(root: Path, paths: list[str], cache: Path, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Đặc trưng ResNet-50 (ImageNet, IMAGENET1K_V2) đã chuẩn hoá L2 của ảnh gốc và ảnh lật ngang.

    Khoá cache gồm EMBED_TAG và danh sách ảnh, nên đổi model, tiền xử lý hay dữ liệu đều tính lại.
    """
    key = hashlib.md5((EMBED_TAG + "\n" + "\n".join(paths)).encode()).hexdigest()
    if cache.exists():
        z = np.load(cache)
        if str(z["key"]) == key:
            return z["feats"], z["feats_flip"]
    import torch
    import torchvision
    from torch.utils.data import DataLoader

    from wastenet.utils import get_device

    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    device = get_device()
    model.eval().to(device)
    feats, feats_flip = [], []
    with torch.inference_mode():
        for x, xf in DataLoader(_EmbedDataset(root, paths), batch_size=batch, num_workers=4):
            for src, dst in ((x, feats), (xf, feats_flip)):
                f = model(src.to(device)).float().cpu().numpy()
                dst.append(f / np.linalg.norm(f, axis=1, keepdims=True))
    f, ff = np.concatenate(feats).astype(np.float32), np.concatenate(feats_flip).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, key=key, feats=f, feats_flip=ff)
    return f, ff


def linear_probe(feats: np.ndarray, df: pd.DataFrame, groups: np.ndarray, folds: int = 5) -> pd.DataFrame:
    """Xác suất out-of-fold của nhãn đã cho; GroupKFold theo cụm trùng để ảnh trùng không lọt sang fold khác."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    proba = np.zeros((len(df), len(CLASSES)), dtype=np.float32)
    for tr, te in GroupKFold(n_splits=folds).split(feats, y, groups=groups):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(feats[tr], y[tr])
        proba[np.ix_(te, clf.classes_)] = clf.predict_proba(feats[te])
    pred = proba.argmax(1)
    return pd.DataFrame({
        "path": df["path"], "label": df["label"], "domain": df["domain"],
        "pred": [CLASSES[i] for i in pred], "p_label": proba[np.arange(len(df)), y],
        "p_pred": proba.max(1),
    })


# ----------------------------------------------------------------------------- ảnh ghép
def _thumb(path: Path, size: int) -> Image.Image:
    im = load_image(path, short_side=None)
    im.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), (235, 235, 235))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def contact_sheet(items: list[tuple[str, str]], root: Path, out: Path, cols: int = 8,
                  size: int = 128, title: str = "") -> None:
    """items: (đường dẫn tương đối, chú thích ASCII)."""
    if not items:
        return
    cap_h, head = 26, (24 if title else 0)
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, head + rows * (size + cap_h)), "white")
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((4, 4), title, fill="black")
    for k, (rel, cap) in enumerate(items):
        x, y = (k % cols) * size, head + (k // cols) * (size + cap_h)
        if not rel:  # ô trống để giữ thẳng hàng
            continue
        try:
            sheet.paste(_thumb(root / rel, size), (x, y))
        except Exception:  # noqa: BLE001
            draw.rectangle([x, y, x + size - 1, y + size - 1], outline="red")
        for li, line in enumerate(cap.split("\n")[:2]):
            draw.text((x + 2, y + size + 1 + li * 12), line[:24], fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def pair_sheet(pairs: pd.DataFrame, root: Path, out: Path, metric: str, n: int, title: str) -> None:
    items = []
    for _, r in pairs.head(n).iterrows():
        v = r[metric]
        tag = f"{metric}={v:.3f}" if isinstance(v, float) else f"{metric}={v}"
        items.append((r["path_a"], f"{r['label_a'][:16]}\n{r['domain_a'][:8]} {tag}"))
        items.append((r["path_b"], f"{r['label_b'][:16]}\n{r['domain_b'][:8]} {r['kind']}"))
    contact_sheet(items, root, out, cols=8, title=title)


# ----------------------------------------------------------------------------- 5. phân bố
def split_preview(df: pd.DataFrame) -> pd.DataFrame:
    core = df[df["split_policy"] == "any"]
    t = pd.crosstab(core["label"], core["domain"]).reindex(CLASSES, fill_value=0)
    rows = []
    for lab, r in t.iterrows():
        n_val = sum(round(r[d] * RATIOS[1]) for d in CORE_DOMAINS)
        n_train = sum(round(r[d] * RATIOS[0]) for d in CORE_DOMAINS)
        n_test = int(r.sum()) - n_train - n_val
        extras = int(((df["label"] == lab) & (df["split_policy"] == "train_only")).sum())
        rows.append({"label": lab, "core_default": int(r["default"]), "core_real_world": int(r["real_world"]),
                     "core_total": int(r.sum()), "extras_train_only": extras,
                     "train_est": n_train + extras, "val_est": n_val, "test_est": n_test,
                     "test_real_world_est": int(r["real_world"]) - round(r["real_world"] * RATIOS[0])
                     - round(r["real_world"] * RATIOS[1])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- báo cáo
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw/waste30-clean"))
    ap.add_argument("--out", type=Path, default=Path("reports/data_audit"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--phash-dist", type=int, default=10, help="ghi mọi cặp pHash có khoảng cách <= ngưỡng")
    ap.add_argument("--knn", type=int, default=15, help="số láng giềng CNN lấy làm cặp ứng viên cho mỗi ảnh")
    ap.add_argument("--links-out", type=Path, default=Path("data/splits/dup_links.csv"),
                    help="nơi ghi danh sách cặp trùng cho tools/make_splits.py")
    ap.add_argument("--review", type=Path, default=Path("data/splits/cross_label_review.csv"),
                    help="kết luận xem tay cho các cặp nối khác nhãn (để báo cáo cặp nào còn chưa xem)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root, out = args.root, args.out
    review = load_review(args.review)  # kiểm tra định dạng ngay, trước các bước chạy lâu
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(root / "manifest.csv", keep_default_na=False)
    print(f"[1/5] manifest: {len(df)} dòng")
    issues, mstats = check_manifest(root, df)

    print("[2/5] đọc từng ảnh ...")
    img = scan_images(root, df["path"].tolist(), args.workers)
    df = df.merge(img, on="path", how="left", validate="one_to_one")
    df.to_csv(out / "images.csv", index=False)
    bad = df[df["error"] != ""]
    issues.append({"level": "ERROR" if len(bad) else "OK", "check": "decode",
                   "message": f"{len(bad)} ảnh không đọc được", "count": len(bad)})
    ext_mismatch = df[(df["path"].str.lower().str.endswith(".png")) & (df["magic"] != "png")]
    issues.append({"level": "WARN" if len(ext_mismatch) else "OK", "check": "magic",
                   "message": f"{len(ext_mismatch)} file đuôi .png nhưng nội dung không phải PNG",
                   "count": len(ext_mismatch)})
    for col, label in [("n_frames", "ảnh động nhiều khung"), ("exif_orientation", "ảnh có EXIF xoay")]:
        n = int((df[col].fillna(1) != 1).sum())
        issues.append({"level": "WARN" if n else "OK", "check": col, "message": f"{n} {label}", "count": n})
    n_tr = int(df["transparent"].fillna(False).astype(bool).sum())
    n_tr_real = int((df["alpha_frac"].fillna(0) > 0.01).sum())
    issues.append({"level": "WARN" if n_tr_real else "INFO", "check": "alpha",
                   "message": f"{n_tr} ảnh có kênh trong suốt, {n_tr_real} ảnh có >1% điểm ảnh trong suốt "
                   "(loader ghép lên nền trắng)", "count": n_tr_real})
    flat = df[df["gray_std"].fillna(99) < 8]
    issues.append({"level": "INFO", "check": "flat",
                   "message": f"{len(flat)} ảnh gần như trơn (độ lệch chuẩn mức xám < 8), xem `sheets/flat.png`",
                   "count": len(flat)})
    small = df[(df[["width", "height"]].min(axis=1)) < 128]
    issues.append({"level": "WARN" if len(small) else "OK", "check": "small",
                   "message": f"{len(small)} ảnh có cạnh ngắn < 128 px", "count": len(small)})
    n_warn = int((df["warnings"].fillna("") != "").sum())
    issues.append({"level": "WARN" if n_warn else "OK", "check": "decoder_warnings", "count": n_warn,
                   "message": f"{n_warn} ảnh có cảnh báo khi giải mã (PIL)"})
    icc = df[df["icc"].fillna(False).astype(bool)]
    if len(icc):
        desc = ", ".join(f"{k}: {v}" for k, v in icc["icc_desc"].value_counts().head(8).items())
        doms = ", ".join(f"{k}: {v}" for k, v in icc["domain"].value_counts().items())
        issues.append({"level": "INFO", "check": "icc_profile", "count": len(icc),
                       "message": f"{len(icc)} ảnh có ICC profile nhúng ({desc}); theo miền: {doms}. Loader "
                       "bỏ qua profile (coi mọi ảnh là sRGB), nên ảnh Display P3/Adobe RGB lệch màu nhẹ"})

    print("[3/5] trùng lặp ...")
    ok = df[df["error"] == ""].reset_index(drop=True)
    byte_dups = exact_groups(ok, "md5")
    pix_dups = exact_groups(ok, "pix_md5")
    byte_dups.to_csv(out / "dup_exact_bytes.csv", index=False)
    pix_dups.to_csv(out / "dup_exact_pixels.csv", index=False)
    for name, d, key in [("dup_bytes", byte_dups, "md5"), ("dup_pixels", pix_dups, "pix_md5")]:
        n_groups = d[key].nunique() if len(d) else 0
        cross = int((d.groupby(key)["group_id"].nunique() > 1).sum()) if len(d) else 0
        issues.append({"level": "ERROR" if cross else ("WARN" if len(d) else "OK"), "check": name,
                       "message": f"{len(d)} ảnh trong {n_groups} cụm trùng hệt; {cross} cụm nằm ở "
                       "nhiều group_id (có thể rò rỉ)", "count": len(d)})
    if (ok.groupby("group_id").size() == 1).all():
        issues.append({"level": "WARN", "check": "group_id_singleton", "count": len(ok),
                       "message": "group_id của dataset là duy nhất cho từng ảnh, nên không gom được ảnh gần "
                       "trùng nào; chia dữ liệu phải dùng cụm trùng của dup_links.csv"})

    h, hf = hash_array(ok["phash"]), hash_array(ok["phash_flip"])
    ph = pd.concat([hamming_pairs(h, h, args.phash_dist, symmetric=True),
                    hamming_pairs(hf, h, args.phash_dist, symmetric=False)])
    ph[["i", "j"]] = np.sort(ph[["i", "j"]].to_numpy(), axis=1)

    print("[4/5] đặc trưng ResNet-50 (ảnh gốc và ảnh lật) ...")
    f, ff = embed(root, ok["path"].tolist(), out / "cache" / "resnet50_feats.npz")
    # mọi láng giềng trong top-k đều là ứng viên, không đặt mức sàn cosine (xem wastenet.data.dedup)
    cand = (pd.concat([ph[["i", "j"]], knn_pairs(f, ff, -1.0, k=args.knn)])
            .drop_duplicates().sort_values(["i", "j"], ignore_index=True))
    ci, cj = cand["i"].to_numpy(), cand["j"].to_numpy()
    cand["cos"] = flip_cos(ci, cj, f, ff).round(4)
    cand["phash"] = flip_phash(ci, cj, h, hf)
    print(f"    khớp điểm ảnh (NCC) cho {len(cand)} cặp ứng viên (khoảng 20 phút với 8 tiến trình) ...")
    paths = ok["path"].to_numpy()
    cand["ncc"] = ncc_scores(root, list(zip(paths[ci], paths[cj], strict=True)), args.workers).round(4)
    # Nền của từng ảnh (xem wastenet.data.dedup): cosine tới láng giềng thứ BG_RANK, trung vị NCC tới các
    # láng giềng hạng BG_NCC_RANKS (chỉ cần cho ảnh có cặp NCC vượt ngưỡng).
    n_img = len(ok)
    bg_cos_img = neighbors(f, ff, np.arange(n_img), [BG_RANK])[1][:, 0]
    bg_ncc_img = np.full(n_img, np.nan, dtype=np.float32)
    hot_pair = (cand["ncc"] >= LINK_NCC).to_numpy()
    hot = np.unique(np.concatenate([ci[hot_pair], cj[hot_pair]]))
    if len(hot):
        print(f"    nền NCC cho {len(hot)} ảnh ...")
        ref = neighbors(f, ff, hot, BG_NCC_RANKS)[0]
        ref_ncc = ncc_scores(root, list(zip(paths[np.repeat(hot, len(BG_NCC_RANKS))], paths[ref.ravel()],
                                            strict=True)), args.workers)
        bg_ncc_img[hot] = np.median(ref_ncc.reshape(len(hot), -1), axis=1)
    cand["bg_cos"] = np.maximum(bg_cos_img[ci], bg_cos_img[cj]).round(4)
    cand["bg_ncc"] = np.fmax(bg_ncc_img[ci], bg_ncc_img[cj]).round(4)
    cand["cos_margin"] = (cand["cos"] - cand["bg_cos"]).round(4)
    cand["ncc_margin"] = (cand["ncc"] - cand["bg_ncc"]).round(4)
    cand["link"], cand["evidence"] = decide_links(cand["cos"], cand["ncc"], cand["bg_cos"], cand["bg_ncc"],
                                                  cand["phash"])
    cand["cnn_alone"] = decide_links(cand["cos"], np.nan, cand["bg_cos"], np.nan)[0]
    cand = describe_pairs(ok, cand)
    links = cand[cand["link"]].reset_index(drop=True)
    cand.drop(columns=["i", "j"]).to_csv(out / "pair_candidates.csv", index=False)
    link_cols = ["path_a", "path_b", "evidence", "cos", "bg_cos", "ncc", "bg_ncc", "phash", "label_a", "label_b",
                 "domain_a", "domain_b", "kind"]
    links[link_cols].to_csv(out / "dup_links.csv", index=False)
    if args.links_out:
        args.links_out.parent.mkdir(parents=True, exist_ok=True)
        links[link_cols].to_csv(args.links_out, index=False)

    roots = connected_components(len(ok), links["i"], links["j"])
    ok["dup_cluster"] = [f"c{r:05d}" for r in roots]
    size = ok.groupby("dup_cluster")["path"].transform("size")
    ok["dup_cluster_size"] = size
    multi = ok[size > 1]
    cl = multi.groupby("dup_cluster")
    pixel, content = links["evidence"] == "pixel", links["evidence"] == "content"
    cl_stats = {
        "cặp nối": len(links),
        "  - nối nhờ khớp điểm ảnh (NCC)": int(pixel.sum()),
        "    trong đó CNN một mình sẽ bỏ sót": int((pixel & ~links["cnn_alone"]).sum()),
        "  - chỉ nhờ CNN (rất giống về nội dung)": int(content.sum()),
        "ảnh nằm trong cụm trùng": len(multi),
        "số cụm (>= 2 ảnh)": cl.ngroups,
        "ảnh không độc lập (= ảnh trong cụm - số cụm)": len(multi) - cl.ngroups,
        "cụm lớn nhất": int(size.max()),
        "cụm >= 10 ảnh": int((cl.size() >= 10).sum()),
        "cụm có cả default và real_world": int((cl["domain"].agg(lambda x: {"default", "real_world"} <= set(x))).sum()),
        "cụm nối ảnh core với ảnh train-only": int((cl["split_policy"].nunique() > 1).sum()),
        "cụm chứa nhiều nhãn": int((cl["label"].nunique() > 1).sum()),
    }
    ok[["path", "label", "domain", "split_policy", "dup_cluster", "dup_cluster_size"]].to_csv(
        out / "dup_clusters.csv", index=False)
    issues.append({"level": "WARN" if len(links) else "OK", "check": "near_duplicates", "count": len(multi),
                   "message": f"{len(links)} cặp trùng/gần trùng ({len(multi)} ảnh, {cl.ngroups} cụm) mà group_id "
                   f"không gom; {cl_stats['cụm có cả default và real_world']} cụm vắt qua default và real_world"})
    n_mix = cl_stats["cụm nối ảnh core với ảnh train-only"]
    issues.append({"level": "WARN" if n_mix else "OK", "check": "extra_leak", "count": n_mix,
                   "message": f"{n_mix} cụm nối ảnh train-only với ảnh core (ảnh train-only phải bỏ nếu ảnh core "
                   "cùng cụm vào val/test)"})
    # Cặp nối khác nhãn: không tự quyết được "cùng ảnh, nhãn mâu thuẫn" hay "hai vật thể trông giống nhau"
    # (NCC trên sản phẩm trơn vẫn cao giữa hai ảnh khác nhau), nên liệt kê kèm kết luận xem tay hiện có.
    cross = review_cross_label(links, ok.set_index("path")["label"], review)
    stale = stale_review_rows(cross, review)
    scores = links[["path_a", "path_b", "cos", "ncc", "bg_ncc", "phash", "kind", "domain_a", "domain_b"]].copy()
    swap = scores["path_a"].to_numpy() > scores["path_b"].to_numpy()
    for x, y in (("path_a", "path_b"), ("domain_a", "domain_b")):
        a, b = scores[x].to_numpy(copy=True), scores[y].to_numpy(copy=True)
        scores[x], scores[y] = np.where(swap, b, a), np.where(swap, a, b)
    cross = cross.merge(scores, on=["path_a", "path_b"], how="left", validate="one_to_one")
    cross.to_csv(out / "cross_label_pairs.csv", index=False)
    n_pending = int((cross["status"] != "reviewed").sum())
    cross_stats = {"pairs": len(cross), "pixel": int((cross["evidence"] == "pixel").sum()),
                   "content": int((cross["evidence"] == "content").sum()),
                   "conflict": int((cross["verdict"] == "conflict").sum()),
                   "ok": int((cross["verdict"] == "ok").sum()), "pending": n_pending,
                   "stale_review_rows": len(stale)}
    issues.append({"level": "WARN" if n_pending else "INFO", "check": "cross_label", "count": len(cross),
                   "message": f"{len(cross)} cặp nối khác nhãn ({cross_stats['pixel']} nhờ khớp điểm ảnh, "
                   f"{cross_stats['content']} chỉ nhờ CNN). Đã xem tay: {cross_stats['conflict']} conflict (cùng "
                   f"ảnh, nhãn mâu thuẫn), {cross_stats['ok']} ok (hai vật thể khác nhau); chưa xem hoặc nhãn đã "
                   f"đổi: {n_pending}. Kết luận ở `{args.review}`"
                   + (f"; {len(stale)} dòng kết luận không còn ứng với cặp nào" if len(stale) else "")})

    sheets = out / "sheets"
    pair_sheet(links[pixel].sort_values("ncc_margin"), root, sheets / "dup_links_pixel_borderline.png",
               "ncc_margin", 24, "Noi nho NCC, NCC - nen nho nhat - kiem tra nguong co qua long khong")
    pair_sheet(links[content].sort_values("cos_margin"), root, sheets / "dup_links_content_borderline.png",
               "cos_margin", 24, "Noi chi nho CNN, cos - nen nho nhat - kiem tra nguong co qua long khong")
    pair_sheet(links[pixel & ~links["cnn_alone"]].sort_values("cos"), root,
               sheets / "dup_links_pixel_lowcos.png", "cos", 24, "Khop diem anh nhung CNN mot minh se bo sot")
    rest = cand[~cand["link"]]
    pair_sheet(rest.sort_values("ncc", ascending=False), root, sheets / "dup_nonlinks_ncc.png", "ncc", 24,
               "KHONG noi, NCC cao nhat - kiem tra nguong co qua chat khong")
    pair_sheet(rest.sort_values("cos", ascending=False), root, sheets / "dup_nonlinks_cos.png", "cos", 24,
               "KHONG noi, cosine cao nhat - kiem tra nguong co qua chat khong")
    pending_first = cross["status"].map({"unreviewed": 0, "label_changed": 1, "reviewed": 2})
    pair_sheet(cross.assign(_order=pending_first).sort_values(["_order", "ncc"], ascending=[True, False]), root,
               sheets / "cross_label_pairs.png", "ncc", 96,
               "Cap noi khac nhan: xem tay, ghi ket luan vao data/splits/cross_label_review.csv")
    top_clusters = multi["dup_cluster"].value_counts().head(4).index
    contact_sheet([(r.path, f"{r.dup_cluster} {r.label[:12]}\n{r.domain[:10]}")
                   for c in top_clusters for r in multi[multi["dup_cluster"] == c].itertuples()][:48],
                  root, sheets / "dup_clusters_largest.png", title="4 cum trung lon nhat")

    ev_tbl = pd.DataFrame([{
        "bằng chứng": name, "cặp nối": int(m.sum()),
        "core-core": int((m & (links["kind"] == "core-core")).sum()),
        "core-extra": int((m & (links["kind"] == "core-extra")).sum()),
        "extra-extra": int((m & (links["kind"] == "extra-extra")).sum()),
        "khác nhãn": int((m & ~links["same_label"]).sum()),
    } for name, m in [("khớp điểm ảnh (NCC)", pixel), ("chỉ CNN", content)]])

    print("    linear probe ...")
    probe = linear_probe(f, ok, groups=roots)
    probe.to_csv(out / "label_probe.csv", index=False)
    sus = probe[(probe["p_label"] < 0.05) & (probe["p_pred"] > 0.7)].sort_values("p_label")
    sus.to_csv(out / "label_suspects.csv", index=False)
    issues.append({"level": "INFO", "check": "label_probe", "count": len(sus),
                   "message": f"{len(sus)} ảnh có nhãn đáng ngờ (p(nhãn) < 0,05 và model tự tin > 0,7 "
                   "vào lớp khác); cần xem tay, không tự động sửa"})
    contact_sheet([(r.path, f"{r.label[:14]}>{r.pred[:9]}\n{r.domain[:6]} p={r.p_label:.2f}")
                   for r in sus.head(48).itertuples()], root,
                  sheets / "label_suspects.png", title="Nhan dang ngo: nhan > model doan")

    print("[5/5] phân bố, ảnh ghép, báo cáo ...")
    prev = split_preview(df)
    prev.to_csv(out / "split_preview.csv", index=False)
    for lab in CLASSES:
        items = []
        for dom, k in [("default", 12), ("real_world", 12), (None, 8)]:
            sub = df[(df["label"] == lab) & ((df["domain"] == dom) if dom else (df["split_policy"] == "train_only"))]
            for r in sub.sample(min(k, len(sub)), random_state=int(rng.integers(1 << 31))).itertuples():
                items.append((r.path, f"{r.domain[:10]}\n{r.source[:16]}"))
        contact_sheet(items, root, out / "sheets" / "classes" / f"{lab}.png", title=f"{lab}")
    for part in range(2):
        items = []
        for lab in CLASSES[part * 15:(part + 1) * 15]:
            for dom, k in [("default", 4), ("real_world", 3), (None, 3)]:
                sub = df[(df["label"] == lab) & ((df["domain"] == dom) if dom else (df["split_policy"] == "train_only"))]
                pick = sub.sample(min(k, len(sub)), random_state=int(rng.integers(1 << 31)))
                items += [(r.path, f"{lab[:20]}\n{r.domain[:10]}") for r in pick.itertuples()]
                items += [("", "")] * (k - len(pick))
        contact_sheet(items, root, out / "sheets" / f"overview_{part + 1}.png", cols=10, size=96,
                      title=f"Tong quan lop {part * 15 + 1}-{part * 15 + 15}: 4 default, 3 real_world, 3 train-only")
    relabel = df[df["path"].str.split("/").str[1] != df["label"]]
    relabel = relabel[relabel["path"].str.startswith("alistairking/")]
    contact_sheet([(r.path, f"{r.path.split('/')[1][:12]}>\n{r.label[:20]}") for r in relabel.itertuples()],
                  root, out / "sheets" / "relabelled.png", title="Anh doi nhan: thu muc goc > nhan moi")
    alpha = df[df["alpha_frac"].fillna(0) > 0.01].sort_values("alpha_frac", ascending=False)
    contact_sheet([(r.path, f"{r.label[:16]}\nalpha={r.alpha_frac:.2f}") for r in alpha.head(32).itertuples()],
                  root, out / "sheets" / "transparent.png", title="Anh co vung trong suot (da ghep nen trang)")
    contact_sheet([(r.path, f"{r.label[:16]}\nstd={r.gray_std:.1f}") for r in flat.head(32).itertuples()],
                  root, out / "sheets" / "flat.png", title="Anh gan nhu tron")

    level_order = {"ERROR": 0, "WARN": 1, "INFO": 2, "OK": 3}
    issues_df = pd.DataFrame(issues).sort_values("level", key=lambda s: s.map(level_order), kind="stable")
    issues_df.to_csv(out / "issues.csv", index=False)
    summary = {
        "images": len(df), "errors": int((issues_df.level == "ERROR").sum()),
        "warnings": int((issues_df.level == "WARN").sum()),
        "manifest_md5": hashlib.md5((root / "manifest.csv").read_bytes()).hexdigest(),
        "formats": Counter(df["format"].fillna("?")).most_common(),
        "modes": Counter(df["mode"].fillna("?")).most_common(),
        "sizes": Counter(zip(df["width"].fillna(0).astype(int), df["height"].fillna(0).astype(int),
                             strict=True)).most_common(8),
        "relabel_pairs": mstats.get("relabel_pairs", []),
    }
    summary["dup_rule"] = LINK_RULE
    summary["candidate_pairs"] = len(cand)
    summary["dup_clusters"] = {k: int(v) for k, v in cl_stats.items()}
    summary["cross_label"] = cross_stats
    if len(probe):
        probe_acc = (probe["pred"] == probe["label"]).groupby(probe["domain"]).mean().round(4).to_dict()
        summary["linear_probe_oof_acc"] = {"all": round(float((probe["pred"] == probe["label"]).mean()), 4),
                                           **probe_acc}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))

    size_tbl = pd.DataFrame(Counter(zip(df["width"].fillna(0).astype(int),
                                        df["height"].fillna(0).astype(int), strict=True)).most_common(8),
                            columns=["(rộng, cao)", "số ảnh"])
    report = [
        "# Báo cáo kiểm tra dữ liệu Waste-30 Clean",
        "",
        f"Sinh tự động bởi `tools/audit_data.py`. manifest.csv MD5: `{summary['manifest_md5']}`. "
        f"Tổng {len(df)} ảnh.",
        "",
        "## 1. Kết quả các phép kiểm tra",
        "",
        md_table(issues_df[["level", "check", "message"]]),
        "",
        "## 2. Ảnh",
        "",
        f"Định dạng: {summary['formats']}. Chế độ màu: {summary['modes']}.",
        "",
        md_table(size_tbl),
        "",
        "## 3. Ảnh trùng và gần trùng",
        "",
        f"Quy tắc nối hai ảnh: **{LINK_RULE}**. Cặp ứng viên: pHash <= {args.phash_dist} (gồm ảnh lật) và "
        f"{args.knn} láng giềng gần nhất theo cosine ResNet-50, tổng cộng {len(cand)} cặp; khớp điểm ảnh được tính "
        "cho tất cả. Ảnh nối với nhau, trực tiếp hoặc qua ảnh khác, tạo thành một cụm; khi chia dữ liệu, cả cụm "
        "phải nằm chung một tập. Ngưỡng được chọn bằng cách xem ảnh ghép các cặp sát ngưỡng (giải thích chi tiết "
        "trong `src/wastenet/data/dedup.py`).",
        "",
        "Lưu ý khi đọc số liệu: \"khớp điểm ảnh\" chủ yếu so đường viền, nên với sản phẩm trơn (cốc trắng, lọ thủy "
        "tinh) hai ảnh khác nhau vẫn có thể được nối. Nối thừa chỉ làm cụm to hơn, không gây rò rỉ, nên các con số "
        "dưới đây là số cặp được nối, không phải số ảnh chắc chắn trùng. Cặp nối khác nhãn được xem tay "
        f"(`{args.review}`): {cross_stats['conflict']} cặp là cùng ảnh mang nhãn mâu thuẫn, {cross_stats['ok']} cặp "
        f"là hai vật thể khác nhau, {n_pending} cặp chưa xem.",
        "",
        md_table(pd.DataFrame(list(cl_stats.items()), columns=["chỉ số", "giá trị"])),
        "",
        md_table(ev_tbl),
        "",
        "Ảnh ghép để kiểm tra ngưỡng: `sheets/dup_links_pixel_borderline.png`, "
        "`sheets/dup_links_content_borderline.png`, `sheets/dup_links_pixel_lowcos.png`, "
        "`sheets/dup_nonlinks_ncc.png`, `sheets/dup_nonlinks_cos.png`, `sheets/dup_clusters_largest.png`, "
        "`sheets/cross_label_pairs.png`. Danh sách: `dup_links.csv`, `dup_clusters.csv`, `cross_label_pairs.csv`, "
        "`pair_candidates.csv`.",
        "",
    ]
    if len(probe):
        report += ["## 4. Linear probe kiểm tra nhãn", "",
                   f"Độ chính xác out-of-fold (GroupKFold 5 phần theo cụm trùng): {summary['linear_probe_oof_acc']}. "
                   "Đây chỉ là công cụ soát nhãn dùng đặc trưng pretrained, không phải kết quả của đề tài.", "",
                   "Ảnh nhãn đáng ngờ: `sheets/label_suspects.png`, danh sách `label_suspects.csv`.", ""]
    report += ["## 5. Phân bố lớp và cỡ tập dự kiến (ước tính 70/15/15 theo lớp × miền, trước khi gom cụm)", "",
               md_table(prev.sort_values("core_total")), "",
               "## 6. Đổi nhãn", "",
               md_table(pd.DataFrame(summary["relabel_pairs"], columns=["(thư mục gốc, nhãn mới)", "số ảnh"])), "",
               "Ảnh ghép theo lớp: `sheets/classes/<lớp>.png`."]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(issues_df.to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("images", "errors", "warnings")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
