"""Đọc ảnh theo một cách duy nhất cho train, đánh giá, kiểm tra dữ liệu và demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

WHITE = (255, 255, 255)


def has_transparency(im: Image.Image) -> bool:
    return im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)


def to_rgb(im: Image.Image, background: tuple[int, int, int] = WHITE) -> Image.Image:
    """Chuyển về RGB. Ảnh có kênh trong suốt được ghép lên nền trắng.

    Gọi thẳng im.convert("RGB") với ảnh RGBA sẽ bỏ kênh alpha và để lộ màu ẩn dưới vùng
    trong suốt (thường là đen), làm sai lệch ảnh.
    """
    if has_transparency(im):
        rgba = im.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*background, 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB")
    if im.mode != "RGB":
        return im.convert("RGB")
    return im


def resize_short_side(im: Image.Image, short_side: int) -> Image.Image:
    """Đưa cạnh ngắn về `short_side`, giữ tỉ lệ (giống torchvision Resize(int))."""
    w, h = im.size
    if min(w, h) == short_side:
        return im
    if w <= h:
        new_w, new_h = short_side, round(h * short_side / w)
    else:
        new_w, new_h = round(w * short_side / h), short_side
    return im.resize((new_w, new_h), Image.Resampling.BILINEAR)


def prepare_image(im: Image.Image, short_side: int | None = 256) -> Image.Image:
    """Xoay theo EXIF, chuyển RGB (ghép nền trắng nếu trong suốt), đưa cạnh ngắn về `short_side`."""
    im = to_rgb(ImageOps.exif_transpose(im))
    if short_side:
        im = resize_short_side(im, short_side)
    return im


def load_image(path: str | Path, short_side: int | None = 256) -> Image.Image:
    """Mở ảnh từ đĩa rồi xử lý như prepare_image (dùng chung cho train, đánh giá, demo)."""
    with Image.open(path) as im:
        im.load()
        return prepare_image(im, short_side)


def load_array(path: str | Path, short_side: int | None = 256) -> np.ndarray:
    return np.asarray(load_image(path, short_side), dtype=np.uint8)
