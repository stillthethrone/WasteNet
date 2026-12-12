"""Dataset PyTorch đọc từ file chia dữ liệu (split.csv)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from ..classes import CLASS_TO_IDX
from .io import load_array, load_image

SPLIT_COLUMNS = ("path", "label", "domain", "split")


def read_split(split_csv: str | Path, split: str, use_extras: bool = True) -> pd.DataFrame:
    """Lấy các dòng của một tập (train/val/test) từ split.csv.

    use_extras=False bỏ ảnh train-only (external, stylized, worn, restored) khỏi tập train.
    """
    df = pd.read_csv(split_csv)
    missing = set(SPLIT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{split_csv} thiếu cột {sorted(missing)}")
    out = df[df["split"] == split]
    if not use_extras:
        out = out[out["split_policy"] == "any"]
    unknown = set(out["label"]) - set(CLASS_TO_IDX)
    if unknown:
        raise ValueError(f"Nhãn lạ trong {split_csv}: {sorted(unknown)}")
    return out.reset_index(drop=True)


class WasteDataset(Dataset):
    """Trả về (ảnh đã biến đổi, chỉ số nhãn). cache=True nạp sẵn ảnh vào RAM dạng uint8."""

    def __init__(self, df: pd.DataFrame, root: str | Path, transform: Callable | None = None,
                 short_side: int = 256, cache: bool = False):
        self.root = Path(root)
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.domains = df["domain"].tolist() if "domain" in df else [""] * len(df)
        self.targets = [CLASS_TO_IDX[c] for c in self.labels]
        self.transform = transform
        self.short_side = short_side
        self._cache: list[np.ndarray] | None = None
        if cache:
            self._cache = [load_array(self.root / p, short_side)
                           for p in tqdm(self.paths, desc="cache", leave=False)]

    def __len__(self) -> int:
        return len(self.paths)

    def get_image(self, i: int) -> Image.Image:
        if self._cache is not None:
            return Image.fromarray(self._cache[i])
        return load_image(self.root / self.paths[i], self.short_side)

    def __getitem__(self, i: int):
        img = self.get_image(i)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]
