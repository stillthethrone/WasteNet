"""So sánh các lần chạy trên cùng một tập (mặc định test).

* Bảng trung bình ± độ lệch chuẩn qua các seed: accuracy, macro-F1, accuracy theo 3 nhóm rác, ECE.
* So với baseline, theo từng seed và theo ensemble các seed (trung bình xác suất):
  McNemar cho accuracy, bootstrap ghép cặp theo cụm ảnh trùng cho hiệu macro-F1.
  p-value được hiệu chỉnh Holm cho các so sánh ensemble (các dòng theo từng seed không hiệu chỉnh).

  python tools/compare.py --runs outputs/P outputs/A outputs/B1 outputs/B outputs/C outputs/D --baseline A
  python tools/compare.py --runs outputs/B outputs/C --baseline B    # riêng tác dụng của SE (C = B + SE)
Kết quả: <out>/compare_<split>_vs_<baseline>{.md,_summary.csv,_tests.csv}.
Yêu cầu: mọi seed của mọi lần chạy đã có eval/<split>_predictions.csv, _logits.npy, _metrics.json (train ghi sẵn
cho val; test cần tools/evaluate.py --split test), trên cùng một file chia dữ liệu.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wastenet.metrics import group_report, macro_f1, softmax
from wastenet.stats import mcnemar, paired_bootstrap
from wastenet.utils import md_table


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def load_run(run: Path, split: str) -> dict[str, dict]:
    """{seed: {"pred": DataFrame, "logits": ndarray, "metrics": dict}} cho mọi seed đã đánh giá."""
    out = {}
    for d in sorted(run.glob("seed*")):
        csv = d / "eval" / f"{split}_predictions.csv"
        if csv.exists():
            out[d.name] = {"pred": pd.read_csv(csv), "logits": np.load(d / "eval" / f"{split}_logits.npy"),
                           "metrics": json.loads((d / "eval" / f"{split}_metrics.json").read_text())}
            summ = d / "summary.json"
            out[d.name]["params"] = json.loads(summ.read_text())["params"] if summ.exists() else None
    return out


def fmt(v: np.ndarray) -> str:
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True, help="thư mục lần chạy, chứa seed*/")
    ap.add_argument("--baseline", default="A", help="tên thư mục lần chạy làm mốc")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()

    runs = {r.name: load_run(r, args.split) for r in args.runs}
    runs = {k: v for k, v in runs.items() if v}
    if args.baseline not in runs:
        raise SystemExit(f"Không có kết quả {args.split} của baseline {args.baseline}")
    # Mọi lần chạy, mọi seed phải được đánh giá trên cùng danh sách ảnh, cùng thứ tự, cùng nhãn (ví dụ không
    # trộn lần chạy dùng split.csv cũ với lần chạy dùng split.csv mới). Nếu không, McNemar và bootstrap ghép
    # cặp sẽ so dự đoán của những ảnh khác nhau mà không báo lỗi.
    ref = next(iter(runs[args.baseline].values()))["pred"]
    for name, seeds in runs.items():
        for seed, s in seeds.items():
            if not (s["pred"]["path"].equals(ref["path"]) and s["pred"]["y_true"].equals(ref["y_true"])):
                raise SystemExit(f"{name}/{seed}: danh sách ảnh {args.split} khác với {args.baseline} "
                                 "(khác file chia dữ liệu?), không so sánh được.")

    rows = []
    for name, seeds in runs.items():
        acc = np.array([(s["pred"].y_true == s["pred"].y_pred).mean() for s in seeds.values()])
        f1 = np.array([macro_f1(s["pred"].y_true.to_numpy(), s["pred"].y_pred.to_numpy()) for s in seeds.values()])
        grp = np.array([group_report(s["pred"].y_true, s["pred"].y_pred)["group_accuracy"] for s in seeds.values()])
        ece = np.array([s["metrics"]["ece"] for s in seeds.values()])
        params = next(iter(seeds.values()))["params"]
        rows.append({"run": name, "seeds": len(seeds), "params": params, "accuracy": fmt(acc), "macro_f1": fmt(f1),
                     "group_accuracy": fmt(grp), "ece": fmt(ece)})
    table = pd.DataFrame(rows)

    def ensemble(seeds: dict) -> tuple[np.ndarray, pd.DataFrame]:
        first = next(iter(seeds.values()))["pred"]
        for s in seeds.values():
            if not s["pred"]["path"].equals(first["path"]):
                raise ValueError("các seed không đánh giá trên cùng danh sách ảnh")
        probs = np.mean([softmax(s["logits"]) for s in seeds.values()], axis=0)
        return probs.argmax(1), first

    base_pred, base_df = ensemble(runs[args.baseline])
    y = base_df["y_true"].to_numpy()
    groups = base_df["cluster"].to_numpy() if "cluster" in base_df else None
    comps = []
    for name, seeds in runs.items():
        if name == args.baseline:
            continue
        pairs = [("ensemble", base_pred, ensemble(seeds)[0])]
        for seed in sorted(set(seeds) & set(runs[args.baseline])):
            pairs.append((seed, runs[args.baseline][seed]["pred"].y_pred.to_numpy(),
                          seeds[seed]["pred"].y_pred.to_numpy()))
        for tag, pa, pb in pairs:
            mc = mcnemar(pa == y, pb == y)
            bs = paired_bootstrap(y, pa, pb, macro_f1, n_boot=args.n_boot, groups=groups)
            comps.append({"run": name, "vs": args.baseline, "seed": tag,
                          "acc_diff": float((pb == y).mean() - (pa == y).mean()),
                          "mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "mcnemar_p": mc["p_value"],
                          "f1_diff": bs["diff"], "f1_ci_low": bs["ci_low"], "f1_ci_high": bs["ci_high"],
                          "f1_boot_p": bs["p_value"]})
    comp = pd.DataFrame(comps)
    if len(comp):
        ens = comp["seed"] == "ensemble"
        comp.loc[ens, "mcnemar_p_holm"] = holm(comp.loc[ens, "mcnemar_p"].tolist())
        comp.loc[ens, "f1_boot_p_holm"] = holm(comp.loc[ens, "f1_boot_p"].tolist())

    # Tên file có baseline, để các lần so sánh khác nhau (ví dụ C với A, và C với B để tách riêng tác dụng
    # của SE) không ghi đè lên nhau.
    stem = f"compare_{args.split}_vs_{args.baseline}"
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / f"{stem}_summary.csv", index=False)
    comp.to_csv(args.out / f"{stem}_tests.csv", index=False)
    md = [f"# So sánh trên tập {args.split}", "", md_table(table), "",
          f"## So với {args.baseline} (b = {args.baseline} đúng, mô hình kia sai; c = ngược lại)", "",
          md_table(comp) if len(comp) else "(không có)"]
    (args.out / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
