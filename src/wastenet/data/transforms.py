"""Tiền xử lý và tăng cường dữ liệu, dùng chung cho mọi model."""

from __future__ import annotations

import torch
from torchvision.transforms import v2

# Dùng mean/std của ImageNet cho mọi model để lần chạy E (pretrained) dùng chung pipeline.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_normalized_tensor() -> list:
    return [v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]


def build_train_transform(aug: dict, image_size: int = 224) -> v2.Compose:
    t: list = [v2.RandomResizedCrop(image_size, scale=tuple(aug.get("rrc_scale", (0.25, 1.0))),
                                    antialias=True)]
    if aug.get("hflip", True):
        t.append(v2.RandomHorizontalFlip())
    cj = aug.get("color_jitter")
    if cj:
        b, c, s, h = cj
        t.append(v2.ColorJitter(brightness=b, contrast=c, saturation=s, hue=h))
    if aug.get("trivial_augment", False):
        t.append(v2.TrivialAugmentWide())
    t += _to_normalized_tensor()
    p_erase = float(aug.get("random_erasing", 0.0))
    if p_erase > 0:
        t.append(v2.RandomErasing(p=p_erase))
    return v2.Compose(t)


def build_eval_transform(image_size: int = 224, resize_short: int = 256) -> v2.Compose:
    return v2.Compose([v2.Resize(resize_short, antialias=True), v2.CenterCrop(image_size),
                       *_to_normalized_tensor()])


def build_batch_mix(aug: dict, num_classes: int):
    """MixUp/CutMix áp dụng trên cả batch (tùy chọn). Trả về None nếu tắt."""
    if not aug.get("mixup_cutmix", False):
        return None
    return v2.RandomChoice([v2.MixUp(alpha=float(aug.get("mixup_alpha", 0.2)), num_classes=num_classes),
                            v2.CutMix(alpha=float(aug.get("cutmix_alpha", 1.0)), num_classes=num_classes)])
