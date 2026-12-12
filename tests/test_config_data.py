from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from wastenet.config import load_config
from wastenet.data import (
    WasteDataset,
    build_eval_transform,
    build_train_transform,
    load_image,
    read_split,
)
from wastenet.engine import warmup_cosine

ROOT = Path(__file__).resolve().parents[1]


def test_run_configs_inherit_base():
    a = load_config(ROOT / "configs/runs/A.yaml")
    d = load_config(ROOT / "configs/runs/D.yaml", ["optim.lr=0.003", "train.batch_size=32"])
    assert a["model"]["attn"] == "none" and d["model"]["attn"] == "cbam"
    assert d["optim"]["lr"] == 0.003 and d["train"]["batch_size"] == 32
    assert d["optim"]["weight_decay"] == a["optim"]["weight_decay"]
    e = load_config(ROOT / "configs/runs/E.yaml")
    assert e["model"]["arch"] == "torchvision_resnet18" and e["train"]["freeze_backbone_epochs"] > 0
    for name in ("P", "A", "B1", "B", "C", "D", "E"):
        assert load_config(ROOT / f"configs/runs/{name}.yaml")["name"] == name


def test_config_cycle_and_bad_override(tmp_path):
    (tmp_path / "a.yaml").write_text("base: b.yaml\nx: 1\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\ny: 2\n")
    with pytest.raises(ValueError):
        load_config(tmp_path / "a.yaml")
    with pytest.raises(ValueError):
        load_config(ROOT / "configs/runs/A.yaml", ["optim.lr"])


def test_warmup_cosine_schedule():
    vals = [warmup_cosine(s, 100, 10, 0.01) for s in range(100)]
    assert vals[0] == pytest.approx(0.1) and vals[9] == pytest.approx(1.0)
    assert vals[10] == pytest.approx(1.0) and vals[-1] == pytest.approx(0.01, abs=1e-3)
    assert all(a >= b for a, b in zip(vals[10:], vals[11:], strict=False))


def test_load_image_composites_transparency_on_white(tmp_path):
    rgba = np.zeros((10, 20, 4), np.uint8)
    rgba[..., 0] = 255          # đỏ nhưng trong suốt hoàn toàn
    Image.fromarray(rgba, "RGBA").save(tmp_path / "t.png")
    im = load_image(tmp_path / "t.png", short_side=16)
    assert im.mode == "RGB" and im.size == (32, 16)
    assert np.asarray(im).min() == 255


def test_transforms_shapes():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (256, 300, 3), dtype=np.uint8))
    aug = {"rrc_scale": [0.25, 1.0], "hflip": True, "color_jitter": [0.2, 0.2, 0.2, 0.0],
           "trivial_augment": True, "random_erasing": 0.25}
    x = build_train_transform(aug, 224)(im)
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    assert build_eval_transform(224, 256)(im).shape == (3, 224, 224)


def test_read_split_filters(tmp_path):
    df = pd.DataFrame({"path": ["a.png", "b.png", "c.png", "d.png"], "label": ["shoes"] * 4,
                       "domain": ["default", "external", "default", "default"],
                       "split_policy": ["any", "train_only", "any", "any"],
                       "split": ["train", "train", "val", "excluded"]})
    df.to_csv(tmp_path / "s.csv", index=False)
    assert len(read_split(tmp_path / "s.csv", "train")) == 2
    assert len(read_split(tmp_path / "s.csv", "train", use_extras=False)) == 1
    assert read_split(tmp_path / "s.csv", "val")["path"].tolist() == ["c.png"]
    Image.new("RGB", (40, 30), "white").save(tmp_path / "c.png")
    ds = WasteDataset(read_split(tmp_path / "s.csv", "val"), tmp_path, build_eval_transform(32, 36), short_side=36)
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and isinstance(y, int)
