"""Optimizer và lịch learning rate."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..models import head_parameters


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """AdamW/SGD; không weight decay cho bias và tham số BatchNorm (tham số 1 chiều).

    `head_lr` (tuỳ chọn) đặt learning rate riêng cho lớp phân loại cuối (dùng ở lần chạy E).
    """
    lr = float(cfg["lr"])
    wd = float(cfg.get("weight_decay", 0.0))
    head_lr = cfg.get("head_lr")
    head_ids = {id(p) for p in head_parameters(model)} if head_lr is not None else set()
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for p in model.parameters():  # gồm cả tham số đang đóng băng để mở băng sau vẫn được cập nhật
        key = (id(p) in head_ids, p.ndim <= 1)
        groups.setdefault(key, []).append(p)
    param_groups = []
    for (is_head, no_decay), params in sorted(groups.items()):
        group_lr = float(head_lr) if is_head else lr
        param_groups.append({"params": params, "lr": group_lr, "weight_decay": 0.0 if no_decay else wd,
                             "name": f"{'head' if is_head else 'backbone'}{'_no_decay' if no_decay else ''}"})
    name = cfg.get("name", "adamw").lower()
    if name == "adamw":
        return torch.optim.AdamW(param_groups, lr=lr, betas=tuple(cfg.get("betas", (0.9, 0.999))))
    if name == "sgd":
        return torch.optim.SGD(param_groups, lr=lr, momentum=float(cfg.get("momentum", 0.9)),
                               nesterov=bool(cfg.get("nesterov", True)))
    raise ValueError(f"optimizer không hỗ trợ: {name!r}")


def warmup_cosine(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    """Hệ số nhân learning rate: tăng tuyến tính trong warmup rồi giảm theo cosine về min_ratio."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict, steps_per_epoch: int):
    """LambdaLR cập nhật theo từng bước (step), không theo epoch."""
    total = int(cfg["epochs"]) * steps_per_epoch
    warmup = int(round(float(cfg.get("warmup_epochs", 0)) * steps_per_epoch))
    min_ratio = float(cfg.get("min_lr_ratio", 0.0))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, total, warmup, min_ratio))
