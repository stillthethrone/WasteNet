"""Đọc cấu hình YAML có kế thừa (`base:`) và ghi đè từ dòng lệnh (`--set a.b=giá_trị`)."""

from __future__ import annotations

import copy
from collections.abc import Iterable
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Kế thừa vòng tròn: {' -> '.join(map(str, (*seen, path)))}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    bases = data.pop("base", [])
    bases = [bases] if isinstance(bases, str) else bases
    merged: dict = {}
    for b in bases:
        merged = deep_merge(merged, _load(path.parent / b, (*seen, path)))
    return deep_merge(merged, data)


def set_dotted(cfg: dict, key: str, value) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
        if not isinstance(node, dict):
            raise KeyError(f"Không thể gán {key}: {p} không phải mục cấu hình")
    node[parts[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    """overrides dạng "optim.lr=0.002"; giá trị được đọc bằng YAML (số, bool, list...)."""
    cfg = _load(Path(path))
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"Ghi đè phải có dạng khoá=giá_trị, nhận {ov!r}")
        key, raw = ov.split("=", 1)
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def dump_config(cfg: dict, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
