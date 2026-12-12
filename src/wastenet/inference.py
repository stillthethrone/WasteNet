"""Dự đoán cho một ảnh: dùng trong demo và khi cần giải thích kết quả."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

from .classes import CLASSES, load_vn_groups
from .data import build_eval_transform, prepare_image
from .engine.evaluate import load_model
from .gradcam import GradCAM, overlay
from .metrics import softmax
from .models import cam_layer
from .utils import get_device


class Predictor:
    """Predictor("outputs/D/seed0").predict(ảnh_PIL) -> top-k lớp, nhóm rác Việt Nam, cảnh báo nếu không chắc."""

    def __init__(self, run_dir: str | Path, device: str = "auto", checkpoint: str = "best.pt",
                 threshold: float = 0.5):
        run_dir = Path(run_dir)
        self.device = get_device(device)
        self.cfg, self.model = load_model(run_dir, self.device, checkpoint)
        d = self.cfg["data"]
        self.short_side, self.image_size = d["short_side"], d["image_size"]
        self.transform = build_eval_transform(self.image_size, self.short_side)
        calib = run_dir / "calibration.json"
        self.temperature = json.loads(calib.read_text())["temperature"] if calib.exists() else 1.0
        self.threshold = threshold
        self.vn = load_vn_groups()

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(prepare_image(image, self.short_side)).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, image: Image.Image, top_k: int = 5) -> dict:
        logits = self.model(self._tensor(image)).float().cpu().numpy()
        probs = softmax(logits, self.temperature)[0]
        order = probs.argsort()[::-1][:top_k]
        top = []
        for i in order:
            c = CLASSES[i]
            info = self.vn["classes"][c]
            top.append({"class": c, "vi": info["vi"], "prob": float(probs[i]), "group": info["group"]})
        best = self.vn["classes"][top[0]["class"]]
        group = self.vn["groups"][str(best["group"])]
        return {"top": top, "group": best["group"], "group_name": group["name"], "section": best.get("section"),
                "ambiguous": bool(best.get("ambiguous")), "note": best.get("note", ""),
                "uncertain": top[0]["prob"] < self.threshold, "temperature": self.temperature}

    def gradcam(self, image: Image.Image, class_index: int | None = None) -> Image.Image:
        """Ảnh đã cắt giữa (như lúc model nhìn thấy) phủ bản đồ Grad-CAM."""
        img = prepare_image(image, self.short_side)
        view = v2.CenterCrop(self.image_size)(img)
        with GradCAM(self.model, cam_layer(self.model)) as cam:
            heat, _ = cam(self._tensor(image), class_index)
        return overlay(view, heat[0])
