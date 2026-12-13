"""Vòng lặp huấn luyện: AMP (CUDA), warmup + cosine theo bước, label smoothing, MixUp/CutMix tuỳ chọn,
đóng băng backbone vài epoch đầu (lần chạy E), lưu/tiếp tục checkpoint, chọn model tốt nhất theo
macro-F1 trên val. Không bao giờ đụng tới tập test.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..classes import CLASSES
from ..config import dump_config
from ..data import WasteDataset, build_batch_mix, build_train_transform, read_split
from ..metrics import fit_temperature, macro_f1, nll, softmax
from ..models import build_model, head_parameters
from ..utils import autocast, env_info, get_device, seed_worker, set_seed
from .evaluate import check_split_md5, make_eval_loader, metrics_bundle, predict, predictions_frame
from .optim import build_optimizer, build_scheduler


def set_backbone_frozen(model: nn.Module, frozen: bool) -> None:
    """Đóng/mở băng mọi tham số trừ lớp phân loại. Khi đóng băng, BatchNorm của backbone để ở eval."""
    head = {id(p) for p in head_parameters(model)}
    for p in model.parameters():
        if id(p) not in head:
            p.requires_grad_(not frozen)
    if frozen:
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def _rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# Các mục cấu hình không ảnh hưởng tới kết quả train, nên được phép khác khi --resume (ví dụ train trên
# Kaggle rồi tiếp tục ở máy khác).
RESUME_FREE_KEYS = ("paths", "eval", "data.num_workers", "data.cache", "train.device")


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def run_signature(cfg: dict, max_steps: int | None = None) -> dict:
    """Các mục cấu hình quyết định kết quả train; được lưu trong last.pt để kiểm tra khi --resume."""
    sig = {k: v for k, v in _flatten(cfg).items()
           if not any(k == f or k.startswith(f + ".") for f in RESUME_FREE_KEYS)}
    sig["max_steps"] = max_steps
    return sig


def _signature_diff(old: dict, new: dict) -> list[str]:
    return [f"{k}: {old.get(k)!r} -> {new.get(k)!r}"
            for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]


def _atomic_save(obj: dict, path: Path) -> None:
    """Ghi ra file tạm rồi đổi tên, để bị ngắt giữa lúc ghi cũng không làm hỏng checkpoint đang có."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(cfg: dict, out_dir: str | Path, resume: bool = False, max_steps: int | None = None) -> dict:
    """Train theo cấu hình đã nạp. max_steps (chỉ để chạy thử) dừng mỗi epoch sau ngần ấy bước."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tcfg, dcfg = cfg["train"], cfg["data"]
    seed = int(tcfg.get("seed", 0))
    set_seed(seed, bool(tcfg.get("deterministic", False)))
    device = get_device(tcfg.get("device", "auto"))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    channels_last = bool(tcfg.get("channels_last", True)) and device.type == "cuda"

    # Kiểm tra trước khi ghi bất cứ thứ gì vào thư mục lần chạy (config.yaml phải luôn khớp với checkpoint).
    last_path, best_path = out / "last.pt", out / "best.pt"
    signature = run_signature(cfg, max_steps)
    ck = None
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        diff = _signature_diff(ck.get("signature", signature), signature)
        if diff:
            raise RuntimeError(f"{out}: cấu hình khác với lần chạy đang có nên không tiếp tục được "
                               f"({'; '.join(diff[:8])}). Dùng --tag hoặc --out khác cho cấu hình mới.")
    elif resume and best_path.exists():
        raise RuntimeError(f"{out}: không có last.pt để tiếp tục nhưng đã có best.pt của một lần chạy khác; "
                           "train lại từ đầu sẽ ghi đè lên nó. Dùng --out khác, hoặc tự xoá thư mục nếu chắc chắn.")

    root = Path(cfg["paths"]["data_root"])
    split_csv = Path(cfg["paths"]["split_csv"])
    split_md5 = check_split_md5(split_csv, dcfg.get("split_md5"))
    dump_config(cfg, out / "config.yaml")
    (out / "env.json").write_text(json.dumps({**env_info(device), "split_md5": split_md5}, indent=2))

    train_df = read_split(split_csv, "train", use_extras=bool(dcfg.get("use_extras", True)))
    val_df = read_split(split_csv, "val", use_extras=False)
    train_ds = WasteDataset(train_df, root, build_train_transform(cfg["augment"], dcfg["image_size"]),
                            short_side=dcfg["short_side"], cache=bool(dcfg.get("cache", False)))
    nw = int(dcfg.get("num_workers", 4))
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, drop_last=True,
                              num_workers=nw, pin_memory=device.type == "cuda", persistent_workers=nw > 0,
                              worker_init_fn=seed_worker, generator=g)
    val_df = val_df.assign(y_true=val_df["label"].map({c: i for i, c in enumerate(CLASSES)}))
    val_loader = make_eval_loader(cfg, val_df, root)
    steps_per_epoch = min(len(train_loader), max_steps) if max_steps else len(train_loader)

    model = build_model(cfg["model"]).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = build_optimizer(model, cfg["optim"])
    scheduler = build_scheduler(optimizer, cfg["schedule"], steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(tcfg.get("label_smoothing", 0.0)))
    mix = build_batch_mix(cfg["augment"], len(CLASSES))
    epochs = int(cfg["schedule"]["epochs"])
    freeze_epochs = int(tcfg.get("freeze_backbone_epochs", 0))
    grad_clip = tcfg.get("grad_clip")
    patience = tcfg.get("early_stop_patience")

    start_epoch, best, best_epoch, history = 0, -1.0, -1, []
    if ck is not None:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        _set_rng_state(ck["rng"])
        start_epoch, best, best_epoch, history = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["history"]
        print(f"Tiếp tục từ epoch {start_epoch} (best macro-F1 {best:.4f} ở epoch {best_epoch})")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg.get('name', '?')} | seed {seed} | {device} | AMP {use_amp} | {n_params:,} tham số | "
          f"train {len(train_ds)} ảnh, val {len(val_df)} ảnh | {steps_per_epoch} bước/epoch")

    for epoch in range(start_epoch, epochs):
        frozen = epoch < freeze_epochs
        model.train()
        set_backbone_frozen(model, frozen)
        t0 = time.time()
        loss_sum, correct, seen = 0.0, 0, 0
        for step, (x, y) in enumerate(train_loader):
            if max_steps and step >= max_steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            target = y
            if mix is not None:
                x, target = mix(x, y)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with autocast(device, use_amp):
                logits = model(x)
                loss = criterion(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss = {loss.item()} ở epoch {epoch}, bước {step}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            seen += len(y)

        val_logits, val_y = predict(model, val_loader, device, amp=use_amp, channels_last=channels_last)
        val_prob = softmax(val_logits)
        val_pred = val_prob.argmax(1)
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "frozen": frozen,
               "train_loss": loss_sum / max(seen, 1), "train_acc": correct / max(seen, 1),
               "val_loss": nll(val_prob, val_y), "val_acc": float((val_pred == val_y).mean()),
               "val_macro_f1": macro_f1(val_y, val_pred), "time_s": round(time.time() - t0, 1)}
        history.append(row)
        improved = row["val_macro_f1"] > best
        if improved:
            best, best_epoch = row["val_macro_f1"], epoch
            _atomic_save({"model": model.state_dict(), "epoch": epoch, "val": row}, best_path)
        _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                      "best": best, "best_epoch": best_epoch, "history": history, "rng": _rng_state(),
                      "signature": signature}, last_path)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"epoch {epoch + 1:3d}/{epochs} | loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
              f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} F1 {row['val_macro_f1']:.4f}"
              f"{' *' if improved else ''} | {row['time_s']}s")
        if not math.isfinite(row["val_loss"]):
            raise FloatingPointError("val loss không hữu hạn")
        if patience and epoch - best_epoch >= int(patience):
            print(f"Dừng sớm: macro-F1 trên val không tăng trong {patience} epoch")
            break

    # Model tốt nhất: dự đoán val, hiệu chỉnh nhiệt độ (temperature scaling) trên val.
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True)["model"])
    val_logits, _ = predict(model, val_loader, device, amp=use_amp, channels_last=channels_last)
    temperature = fit_temperature(val_logits, val_df["y_true"].to_numpy())
    (out / "calibration.json").write_text(json.dumps({"temperature": temperature, "fitted_on": "val"}, indent=2))
    scalars, _ = metrics_bundle(val_df, val_logits, temperature)
    (out / "eval").mkdir(exist_ok=True)
    np.save(out / "eval" / "val_logits.npy", val_logits.astype(np.float32))
    predictions_frame(val_df, val_logits).to_csv(out / "eval" / "val_predictions.csv", index=False)
    # Cùng bộ file với tools/evaluate.py --split val, để tools/compare.py --split val dùng được ngay sau khi train.
    (out / "eval" / "val_metrics.json").write_text(json.dumps(scalars, indent=2, ensure_ascii=False))
    summary = {"best_epoch": best_epoch, "best_val_macro_f1": best, "epochs_run": len(history),
               "params": n_params, "val": scalars}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
