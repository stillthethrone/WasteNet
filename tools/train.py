"""Train một lần chạy.

Ví dụ:
  python tools/train.py --config configs/runs/A.yaml --seed 0
  python tools/train.py --config configs/runs/A.yaml --seed 0 --set optim.lr=0.003 --tag lr3e-3
  python tools/train.py --config configs/runs/A.yaml --seed 0 --resume      # tiếp tục từ last.pt
Kết quả nằm ở <paths.out_dir>/<name>[_<tag>]/seed<seed>/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wastenet.config import load_config, set_dotted
from wastenet.engine import train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=None, help="ghi đè train.seed")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KHOÁ=GIÁ_TRỊ")
    ap.add_argument("--tag", default="", help="hậu tố cho thư mục kết quả, ví dụ lr3e-3")
    ap.add_argument("--out", type=Path, default=None, help="thư mục kết quả (mặc định tự đặt tên)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None, help="chỉ để chạy thử: số bước mỗi epoch")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.seed is not None:
        set_dotted(cfg, "train.seed", args.seed)
    seed = cfg["train"]["seed"]
    name = cfg.get("name", args.config.stem) + (f"_{args.tag}" if args.tag else "")
    out = args.out or Path(cfg["paths"]["out_dir"]) / name / f"seed{seed}"
    summary = train(cfg, out, resume=args.resume, max_steps=args.max_steps)
    print(json.dumps({k: summary[k] for k in ("best_epoch", "best_val_macro_f1", "epochs_run")}, indent=2))
    print(f"Kết quả: {out}")


if __name__ == "__main__":
    main()
