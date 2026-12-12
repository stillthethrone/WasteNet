"""Đo chi phí của từng model: số tham số, MACs, dung lượng trọng số, độ trễ suy luận (batch 1).

  python tools/benchmark.py --configs configs/runs/P.yaml configs/runs/A.yaml ... --device cpu
MACs chỉ đếm conv và linear (bỏ qua BatchNorm, hàm kích hoạt, phép nhân từng phần tử của SE/CBAM),
nên là cận dưới; dùng để so sánh giữa các model cùng họ.
"""

from __future__ import annotations

import argparse
import io
import statistics
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from wastenet.config import load_config
from wastenet.models import build_model
from wastenet.utils import get_device, md_table


def count_macs(model: nn.Module, size: int = 224) -> int:
    total = 0

    def conv(m, i, o):
        nonlocal total
        total += o.numel() // o.shape[0] * m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups

    def lin(m, i, o):
        nonlocal total
        total += o.numel() // o.shape[0] * m.in_features

    hooks = [m.register_forward_hook(conv) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hooks += [m.register_forward_hook(lin) for m in model.modules() if isinstance(m, nn.Linear)]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return total


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def latency_ms(model: nn.Module, device: torch.device, size: int = 224, warmup: int = 10, reps: int = 50) -> float:
    model = model.to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(warmup):
        model(x)
    sync(device)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        model(x)
        sync(device)
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None, help="số luồng CPU (cố định để so sánh công bằng)")
    ap.add_argument("--out", type=Path, default=Path("reports/benchmark.md"))
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = get_device(args.device)
    rows = []
    for path in args.configs:
        cfg = load_config(path)
        model = build_model({**cfg["model"], "pretrained": False})
        size = cfg["data"]["image_size"]
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        rows.append({"run": cfg.get("name", path.stem),
                     "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
                     "GMACs": round(count_macs(model, size) / 1e9, 3),
                     "weights_MB": round(buf.tell() / 2**20, 1),
                     f"latency_ms_{device.type}": round(latency_ms(model, device, size), 2)})
    df = pd.DataFrame(rows)
    text = (f"# Chi phí model (ảnh {size}x{size}, batch 1, {device}, {torch.get_num_threads()} luồng CPU)\n\n"
            + md_table(df) + "\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
