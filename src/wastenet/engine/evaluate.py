"""Dự đoán và đánh giá một lần chạy đã train trên tập val hoặc test.

Mỗi lần đánh giá được ghi vào <run>/eval_log.jsonl. Tập test chỉ nên đánh giá MỘT lần, sau khi đã chốt
mọi lựa chọn trên val; tools/evaluate.py từ chối đánh giá test lần hai nếu không có --force.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..classes import CLASSES
from ..config import load_config
from ..data import WasteDataset, build_eval_transform, read_split
from ..metrics import (
    classification_report,
    domain_report,
    expected_calibration_error,
    group_report,
    nll,
    softmax,
)
from ..models import build_model
from ..utils import autocast, get_device, md5_file


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = False,
            channels_last: bool = False, tta_hflip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (logits float32 [N, C], nhãn [N]). tta_hflip: trung bình logits của ảnh và ảnh lật."""
    model.eval()
    logits, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with autocast(device, amp):
            out = model(x)
            if tta_hflip:
                out = (out + model(torch.flip(x, dims=[3]))) / 2
        logits.append(out.float().cpu())
        targets.append(y)
    return torch.cat(logits).numpy(), torch.cat(targets).numpy()


def resolve_path(p: str | Path, base: Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() or p.exists() else base / p


def data_root_for(cfg: dict, data_root: str | Path | None = None) -> Path:
    """Thư mục ảnh: data_root nếu có, không thì paths.data_root trong config.yaml của lần chạy."""
    root = Path(data_root or cfg["paths"]["data_root"])
    if not root.is_dir():
        raise FileNotFoundError(
            f"Không thấy thư mục ảnh {root}. Lần chạy train trên Kaggle ghi đường dẫn Kaggle vào config.yaml; "
            "ở máy này hãy chỉ rõ thư mục ảnh, ví dụ --data-root data/raw/waste30-clean.")
    return root


def check_split_md5(split_csv: Path, expected: str | None) -> str:
    actual = md5_file(split_csv)
    if expected and actual != expected:
        raise RuntimeError(f"{split_csv} có MD5 {actual}, khác với data.split_md5 = {expected} trong cấu hình. "
                           "Mọi lần chạy phải dùng cùng một file chia dữ liệu.")
    return actual


def load_model(run_dir: Path, device: torch.device, checkpoint: str = "best.pt") -> tuple[dict, nn.Module]:
    cfg = load_config(run_dir / "config.yaml")
    model = build_model({**cfg["model"], "pretrained": False})
    state = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return cfg, model.to(device).eval()


def make_eval_loader(cfg: dict, df: pd.DataFrame, data_root: Path, batch_size: int | None = None,
                     num_workers: int | None = None) -> DataLoader:
    d = cfg["data"]
    ds = WasteDataset(df, data_root, build_eval_transform(d["image_size"], d["short_side"]),
                      short_side=d["short_side"])
    nw = d.get("num_workers", 4) if num_workers is None else num_workers
    return DataLoader(ds, batch_size=batch_size or cfg["eval"]["batch_size"], shuffle=False,
                      num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=False)


def metrics_bundle(df: pd.DataFrame, logits: np.ndarray, temperature: float | None) -> tuple[dict, dict]:
    """Độ đo dạng số (JSON) và các bảng (per-class, confusion, domain, group)."""
    y = df["y_true"].to_numpy()
    probs = softmax(logits)
    pred = probs.argmax(1)
    rep = classification_report(y, pred, probs)
    grp = group_report(y, pred)
    scalars = {k: rep[k] for k in ("n", "accuracy", "macro_f1", "macro_recall", "weighted_f1", "top3_accuracy",
                                   "top5_accuracy", "nll", "ece")}
    scalars["group_accuracy"] = grp["group_accuracy"]
    scalars["group_recall"] = grp["group_recall"]
    if temperature:
        pt = softmax(logits, temperature)
        scalars.update({"temperature": temperature, "nll_calibrated": nll(pt, y),
                        "ece_calibrated": expected_calibration_error(pt, y)})
    tables = {"per_class": rep["per_class"],
              "confusion": pd.DataFrame(rep["confusion"], index=list(CLASSES), columns=list(CLASSES)),
              "domain": domain_report(df.assign(y_pred=pred)),
              "group_confusion": grp["group_confusion"]}
    scalars["per_domain"] = tables["domain"].set_index("domain")[["n", "accuracy", "macro_f1"]].to_dict("index")
    return scalars, tables


def predictions_frame(df: pd.DataFrame, logits: np.ndarray, temperature: float | None = None) -> pd.DataFrame:
    probs = softmax(logits, temperature or 1.0)
    top = np.argsort(-probs, axis=1)[:, :5]
    out = df[[c for c in ("path", "label", "domain", "source", "cluster") if c in df.columns]].copy()
    out["y_true"] = df["y_true"].to_numpy()
    out["y_pred"] = probs.argmax(1)
    out["pred"] = [CLASSES[i] for i in out["y_pred"]]
    out["correct"] = out["y_true"] == out["y_pred"]
    out["p_pred"] = probs.max(1).round(5)
    out["p_true"] = probs[np.arange(len(out)), out["y_true"]].round(5)
    out["top5"] = ["|".join(CLASSES[i] for i in row) for row in top]
    return out


def evaluate_run(run_dir: str | Path, split: str, device: str = "auto", tta_hflip: bool = False,
                 data_root: str | Path | None = None, split_csv: str | Path | None = None,
                 batch_size: int | None = None, num_workers: int | None = None, tag: str = "") -> dict:
    run_dir = Path(run_dir)
    dev = get_device(device)
    cfg, model = load_model(run_dir, dev)
    root = data_root_for(cfg, data_root)
    split_path = Path(split_csv or cfg["paths"]["split_csv"])
    split_md5 = check_split_md5(split_path, cfg["data"].get("split_md5"))
    df = read_split(split_path, split, use_extras=False)
    df["y_true"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    loader = make_eval_loader(cfg, df, root, batch_size, num_workers)
    logits, y = predict(model, loader, dev, amp=cfg["train"].get("amp", False),
                        channels_last=cfg["train"].get("channels_last", False) and dev.type == "cuda",
                        tta_hflip=tta_hflip)
    assert np.array_equal(y, df["y_true"].to_numpy())
    calib = run_dir / "calibration.json"
    temperature = json.loads(calib.read_text())["temperature"] if calib.exists() else None
    scalars, tables = metrics_bundle(df, logits, temperature)

    name = f"{split}{tag}{'_tta' if tta_hflip else ''}"
    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    np.save(out / f"{name}_logits.npy", logits.astype(np.float32))
    predictions_frame(df, logits).to_csv(out / f"{name}_predictions.csv", index=False)
    for k, t in tables.items():
        t.to_csv(out / f"{name}_{k}.csv", index=k in ("confusion", "group_confusion"))
    (out / f"{name}_metrics.json").write_text(json.dumps(scalars, indent=2, ensure_ascii=False))
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "split": split, "name": name,
              "checkpoint_md5": md5_file(run_dir / "best.pt"), "split_md5": split_md5, "tta_hflip": tta_hflip,
              "accuracy": scalars["accuracy"], "macro_f1": scalars["macro_f1"]}
    with open(run_dir / "eval_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return scalars


def already_evaluated(run_dir: str | Path, split: str) -> bool:
    log = Path(run_dir) / "eval_log.jsonl"
    if not log.exists():
        return False
    return any(json.loads(line)["split"] == split for line in log.read_text().splitlines() if line.strip())
