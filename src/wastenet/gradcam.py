"""Grad-CAM (Selvaraju et al., 2017): vùng ảnh mà model dựa vào để ra quyết định."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Dùng: cam = GradCAM(model, layer); heat, logits = cam(x); cam.close()."""

    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._hook = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self._acts = output
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "_grads", g))

    def __call__(self, x: torch.Tensor, target: torch.Tensor | int | None = None) -> tuple[np.ndarray, torch.Tensor]:
        """x [B, 3, H, W] -> (bản đồ [B, H, W] trong [0, 1], logits). target: lớp cần giải thích (mặc định
        là lớp được dự đoán)."""
        self.model.eval()
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            logits = self.model(x)
            if target is None:
                idx = logits.argmax(1)
            elif isinstance(target, int):
                idx = torch.full((len(x),), target, device=logits.device)
            else:
                idx = target.to(logits.device)
            self.model.zero_grad(set_to_none=True)
            logits.gather(1, idx[:, None]).sum().backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        lo = cam.amin(dim=(1, 2), keepdim=True)
        hi = cam.amax(dim=(1, 2), keepdim=True)
        cam = (cam - lo) / (hi - lo).clamp_min(1e-8)
        return cam.detach().cpu().numpy(), logits.detach()

    def close(self) -> None:
        self._hook.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Phủ bản đồ nhiệt (bảng màu jet) lên ảnh; image phải cùng kích thước với cam."""
    from matplotlib import colormaps

    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    heat_im = Image.fromarray(heat).resize(image.size, Image.BILINEAR)
    return Image.blend(image.convert("RGB"), heat_im, alpha)
