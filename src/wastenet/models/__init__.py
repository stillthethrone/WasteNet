"""Tạo model từ cấu hình."""

from __future__ import annotations

import torch.nn as nn
import torchvision

from .wastenet import CBAM, RUN_PRESETS, SE, BasicBlock, WasteNet

__all__ = ["BasicBlock", "CBAM", "SE", "RUN_PRESETS", "WasteNet", "build_model", "head_parameters",
           "cam_layer"]


def build_model(cfg: dict) -> nn.Module:
    """cfg là mục `model` trong file YAML.

    arch = "wastenet": các lần chạy P, A, B1, B, C, D (khởi tạo ngẫu nhiên).
    arch = "torchvision_resnet18": lần chạy E, ResNet-18 của torchvision, có thể nạp trọng số ImageNet.
    """
    arch = cfg.get("arch", "wastenet")
    num_classes = int(cfg.get("num_classes", 30))
    if arch == "wastenet":
        return WasteNet(
            num_classes=num_classes,
            stem=cfg.get("stem", "resnet"),
            act=cfg.get("act", "relu"),
            attn=cfg.get("attn", "none"),
            skip=bool(cfg.get("skip", True)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    if arch == "torchvision_resnet18":
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if cfg.get("pretrained") else None
        model = torchvision.models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"arch không hợp lệ: {arch!r}")


def head_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Tham số của lớp phân loại cuối (dùng khi đóng băng backbone hoặc đặt lr riêng)."""
    if isinstance(model, WasteNet):
        return list(model.head.parameters())
    if isinstance(model, torchvision.models.ResNet):
        return list(model.fc.parameters())
    raise TypeError(f"Không biết lớp cuối của {type(model).__name__}")


def cam_layer(model: nn.Module) -> nn.Module:
    """Lớp tích chập cuối dùng cho Grad-CAM."""
    if isinstance(model, WasteNet):
        return model.cam_layer
    if isinstance(model, torchvision.models.ResNet):
        return model.layer4[-1]
    raise TypeError(f"Không biết lớp Grad-CAM của {type(model).__name__}")
