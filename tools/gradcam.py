"""Ảnh ghép Grad-CAM để so sánh nơi các model "nhìn" vào.

  python tools/gradcam.py --runs outputs/A/seed0 outputs/D/seed0 --split val --n 16 --out reports/gradcam_val.png
Mặc định chọn ngẫu nhiên ảnh từ tập val (có thể chỉ lấy ảnh model đầu tiên đoán sai: --only-wrong).
Lần chạy train trên Kaggle cần --data-root data/raw/waste30-clean (config.yaml ghi đường dẫn Kaggle).
Cột đầu là đúng vùng cắt giữa mà model nhìn thấy, để so khớp với các cột Grad-CAM.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
from torchvision.transforms import v2

from wastenet.classes import CLASSES
from wastenet.data import load_image
from wastenet.engine.evaluate import data_root_for
from wastenet.inference import Predictor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--only-wrong", action="store_true", help="chỉ lấy ảnh mà lần chạy đầu tiên đoán sai")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-root", type=Path, default=None,
                    help="thư mục ảnh (mặc định: paths.data_root trong config.yaml của lần chạy đầu)")
    ap.add_argument("--out", type=Path, default=Path("reports/gradcam.png"))
    args = ap.parse_args()

    preds = [Predictor(r, device=args.device) for r in args.runs]
    root = data_root_for(preds[0].cfg, args.data_root)
    first = args.runs[0] / "eval" / f"{args.split}_predictions.csv"
    if first.exists():
        df = pd.read_csv(first)
        if args.only_wrong:
            df = df[~df["correct"]]
    elif args.only_wrong:
        raise SystemExit(f"--only-wrong cần {first} (chạy tools/evaluate.py --split {args.split} trước)")
    else:
        split = pd.read_csv(preds[0].cfg["paths"]["split_csv"])
        df = split[split["split"] == args.split]
    df = df.sample(min(args.n, len(df)), random_state=args.seed)

    cell, cap = 224, 30
    cols = 1 + len(preds)
    sheet = Image.new("RGB", (cols * cell, len(df) * (cell + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(df.itertuples()):
        img = load_image(root / row.path, preds[0].short_side)
        y = r * (cell + cap)
        sheet.paste(v2.CenterCrop(preds[0].image_size)(img).resize((cell, cell)), (0, y))
        draw.text((2, y + cell + 2), f"that: {row.label}"[:36], fill="black")
        for c, (run, p) in enumerate(zip(args.runs, preds, strict=True), start=1):
            res = p.predict(img, top_k=1)["top"][0]
            sheet.paste(p.gradcam(img, CLASSES.index(res["class"])).resize((cell, cell)), (c * cell, y))
            ok = "dung" if res["class"] == row.label else "SAI"
            draw.text((c * cell + 2, y + cell + 2), f"{run.parent.name}: {res['class'][:18]} {res['prob']:.2f}",
                      fill="black")
            draw.text((c * cell + 2, y + cell + 15), ok, fill="green" if ok == "dung" else "red")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"Đã lưu {args.out}")


if __name__ == "__main__":
    main()
