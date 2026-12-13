"""Chạy trọn quy trình train -> đánh giá trên một bộ dữ liệu giả rất nhỏ (CPU, vài giây)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from wastenet.classes import CLASSES
from wastenet.config import load_config
from wastenet.engine import (
    already_evaluated,
    build_optimizer,
    evaluate_run,
    set_backbone_frozen,
    train,
)
from wastenet.models import build_model, head_parameters

ROOT = Path(__file__).resolve().parents[1]


def _fake_dataset(root: Path) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for k, c in enumerate(CLASSES):
        color = rng.integers(0, 255, 3)
        for i, split in enumerate(["train", "train", "train", "val", "test"]):
            arr = np.clip(color + rng.normal(0, 20, (40, 40, 3)), 0, 255).astype(np.uint8)
            path = f"{c}/{i}.png"
            (root / c).mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(root / path)
            rows.append({"path": path, "label": c, "domain": "default", "split_policy": "any", "source": "fake",
                         "cluster": f"g{k}_{i}", "cluster_size": 1, "split": split, "reason": ""})
    pd.DataFrame(rows).to_csv(root / "split.csv", index=False)
    return root / "split.csv"


def test_train_then_evaluate(tmp_path):
    split = _fake_dataset(tmp_path / "data")
    cfg = load_config(ROOT / "configs/runs/smoke.yaml", [
        f"paths.data_root={tmp_path / 'data'}", f"paths.split_csv={split}", "data.split_md5=null",
        "data.image_size=32", "data.short_side=36", "data.num_workers=0", "train.device=cpu",
        "train.batch_size=16", "schedule.epochs=2", "schedule.warmup_epochs=1", "eval.batch_size=64"])
    out = tmp_path / "run"
    summary = train(cfg, out)
    for f in ("best.pt", "last.pt", "history.csv", "config.yaml", "env.json", "calibration.json", "summary.json",
              "eval/val_metrics.json", "eval/val_predictions.csv"):
        assert (out / f).exists(), f
    assert not list(out.glob("*.tmp"))
    assert summary["epochs_run"] == 2 and len(pd.read_csv(out / "history.csv")) == 2
    with pytest.raises(FileNotFoundError, match="--data-root"):
        evaluate_run(out, "test", device="cpu", num_workers=0, data_root=tmp_path / "nope")
    assert not already_evaluated(out, "test")
    m = evaluate_run(out, "test", device="cpu", num_workers=0)
    assert m["n"] == 30 and 0.0 <= m["accuracy"] <= 1.0 and "ece_calibrated" in m
    assert already_evaluated(out, "test") and not already_evaluated(tmp_path / "nope", "test")
    preds = pd.read_csv(out / "eval" / "test_predictions.csv")
    assert len(preds) == 30 and set(preds.columns) >= {"path", "y_true", "y_pred", "p_pred", "top5", "cluster"}
    log = [json.loads(x) for x in (out / "eval_log.jsonl").read_text().splitlines()]
    assert log[-1]["split"] == "test"


def test_split_md5_is_enforced(tmp_path):
    split = _fake_dataset(tmp_path / "data")
    cfg = load_config(ROOT / "configs/runs/smoke.yaml", [
        f"paths.data_root={tmp_path / 'data'}", f"paths.split_csv={split}", "data.split_md5=deadbeef",
        "train.device=cpu"])
    try:
        train(cfg, tmp_path / "run")
    except RuntimeError as e:
        assert "MD5" in str(e)
    else:
        raise AssertionError("phải từ chối file chia dữ liệu khác MD5")


def test_resume_refuses_a_different_config(tmp_path):
    split = _fake_dataset(tmp_path / "data")

    def cfg(*extra):
        return load_config(ROOT / "configs/runs/smoke.yaml", [
            f"paths.data_root={tmp_path / 'data'}", f"paths.split_csv={split}", "data.split_md5=null",
            "data.image_size=32", "data.short_side=36", "data.num_workers=0", "train.device=cpu",
            "train.batch_size=16", "schedule.epochs=1", "schedule.warmup_epochs=0", *extra])

    out = tmp_path / "run"
    train(cfg(), out)
    # lr khác: không được "tiếp tục" lần chạy cũ (đã xong) rồi ghi kết quả cũ dưới cấu hình mới
    with pytest.raises(RuntimeError, match="optim.lr"):
        train(cfg("optim.lr=0.003"), out, resume=True)
    assert load_config(out / "config.yaml")["optim"]["lr"] == pytest.approx(1e-3)
    # mục không ảnh hưởng kết quả (batch đánh giá, đường dẫn) được phép khác
    assert train(cfg("eval.batch_size=8"), out, resume=True)["epochs_run"] == 1
    # mất last.pt nhưng còn best.pt: không lặng lẽ train lại từ đầu đè lên
    (out / "last.pt").unlink()
    with pytest.raises(RuntimeError, match="last.pt"):
        train(cfg(), out, resume=True)


def test_optimizer_groups_and_freeze():
    m = build_model({"arch": "torchvision_resnet18", "num_classes": 30, "pretrained": False})
    opt = build_optimizer(m, {"name": "adamw", "lr": 1e-4, "weight_decay": 0.05, "head_lr": 1e-3})
    by_name = {g["name"]: g for g in opt.param_groups}
    assert by_name["head"]["lr"] == 1e-3 and by_name["backbone"]["lr"] == 1e-4
    assert by_name["backbone_no_decay"]["weight_decay"] == 0.0 and by_name["backbone"]["weight_decay"] == 0.05
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(m.parameters()))
    m.train()
    set_backbone_frozen(m, True)
    head = {id(p) for p in head_parameters(m)}
    assert all(p.requires_grad == (id(p) in head) for p in m.parameters())
    assert not m.bn1.training
    set_backbone_frozen(m, False)
    assert all(p.requires_grad for p in m.parameters())
    assert torch.is_grad_enabled()
