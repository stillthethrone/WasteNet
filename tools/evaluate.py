"""Đánh giá một lần chạy trên val hoặc test.

  python tools/evaluate.py --run outputs/A/seed0 --split val
  python tools/evaluate.py --run outputs/A/seed0 --split test     # chỉ làm MỘT lần, khi đã chốt mọi thứ

Tập test chỉ dùng để báo cáo kết quả cuối. Mọi lần đánh giá được ghi vào <run>/eval_log.jsonl;
đánh giá test lần thứ hai cần --force (và phải giải thích trong báo cáo).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wastenet.engine import already_evaluated, evaluate_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, nargs="+", help="một hoặc nhiều thư mục lần chạy")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--tta", action="store_true", help="trung bình dự đoán của ảnh và ảnh lật ngang")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--split-csv", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="cho phép đánh giá test lần nữa")
    args = ap.parse_args()

    refused = []
    for run in args.run:
        # Bỏ qua (không dừng) để các lần chạy khác trong cùng lệnh vẫn được đánh giá; báo lỗi ở cuối.
        if args.split == "test" and already_evaluated(run, "test") and not args.force:
            print(f"{run}: bỏ qua, tập test đã được đánh giá (xem eval_log.jsonl).")
            refused.append(str(run))
            continue
        m = evaluate_run(run, args.split, device=args.device, tta_hflip=args.tta, data_root=args.data_root,
                         split_csv=args.split_csv, batch_size=args.batch_size, num_workers=args.num_workers)
        keys = ("accuracy", "macro_f1", "group_accuracy", "ece", "ece_calibrated")
        print(run, json.dumps({k: round(m[k], 4) for k in keys if k in m}))
    if refused:
        sys.exit(f"Từ chối đánh giá test lần hai cho {len(refused)} lần chạy: {', '.join(refused)}. "
                 "Dùng --force nếu thật sự cần (và giải thích trong báo cáo).")


if __name__ == "__main__":
    main()
