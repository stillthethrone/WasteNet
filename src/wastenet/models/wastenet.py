"""WasteNet: một lớp model cho mọi lần chạy P, A, B1, B, C, D.

Cấu hình mặc định trùng khớp ResNet-18 của torchvision (kiểm thử trong tests/test_models.py).
Mỗi lần chạy chỉ đổi một yếu tố, để so sánh có kiểm soát (ablation).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SE(nn.Module):
    """Squeeze-and-Excitation: chú ý theo kênh (Hu et al., 2018)."""
    def __init__(self, c, act, r=16):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c // r, 1), act(),
            nn.Conv2d(c // r, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x)


class CBAM(nn.Module):
    """CBAM: chú ý theo kênh, rồi theo vị trí (Woo et al., 2018)."""
    def __init__(self, c, act, r=16, k=7):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(c, c // r, 1, bias=False), act(),
            nn.Conv2d(c // r, c, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(x.mean((2, 3), keepdim=True))
                              + self.mlp(x.amax((2, 3), keepdim=True)))
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.spatial(s))


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride, act, attn, skip):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.act = act()
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if attn == "se":
            self.attn = SE(cout, act)
        elif attn == "cbam":
            self.attn = CBAM(cout, act)
        else:
            self.attn = nn.Identity()
        self.skip = skip
        self.down = None
        if skip and (stride != 1 or cin != cout):
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                      nn.BatchNorm2d(cout))

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.attn(self.bn2(self.conv2(out)))
        if self.skip:
            out = out + (x if self.down is None else self.down(x))
        return self.act(out)


class WasteNet(nn.Module):
    """stem: 'resnet' (conv 7x7) | 'deep' (3 conv 3x3); act: 'relu' | 'silu';
    attn: 'none' | 'se' | 'cbam'; skip=False cho CNN thuần, không nối tắt."""
    def __init__(self, num_classes=30, stem="resnet", act="relu", attn="none",
                 skip=True, depths=(2, 2, 2, 2), widths=(64, 128, 256, 512), dropout=0.0):
        super().__init__()
        if stem not in ("resnet", "deep"):
            raise ValueError(f"stem phải là 'resnet' hoặc 'deep', nhận {stem!r}")
        if act not in ("relu", "silu"):
            raise ValueError(f"act phải là 'relu' hoặc 'silu', nhận {act!r}")
        if attn not in ("none", "se", "cbam"):
            raise ValueError(f"attn phải là 'none', 'se' hoặc 'cbam', nhận {attn!r}")
        Act = {"relu": nn.ReLU, "silu": nn.SiLU}[act]
        if stem == "resnet":
            self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False),
                                      nn.BatchNorm2d(64), Act())
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), Act(),
                nn.Conv2d(32, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), Act(),
                nn.Conv2d(32, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), Act())
        self.pool = nn.MaxPool2d(3, 2, 1)
        blocks, cin = [], 64
        for i, (d, w) in enumerate(zip(depths, widths, strict=True)):
            for j in range(d):
                stride = 2 if (i > 0 and j == 0) else 1
                blocks.append(BasicBlock(cin, w, stride, Act, attn, skip))
                cin = w
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(cin, num_classes))
        for m in self.modules():                      # khởi tạo giống torchvision
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.blocks(self.pool(self.stem(x))))

    @property
    def cam_layer(self) -> nn.Module:
        """Lớp dùng cho Grad-CAM: block cuối cùng (feature map 7x7 với ảnh 224)."""
        return self.blocks[-1]


RUN_PRESETS: dict[str, dict] = {
    "P": dict(skip=False),                              # CNN thuần 18 lớp (không nối tắt)
    "A": dict(),                                        # ResNet-18 chuẩn (baseline)
    "B1": dict(stem="deep"),                            # A + stem 3 conv 3x3 (tùy chọn)
    "B": dict(stem="deep", act="silu"),                 # + SiLU
    "C": dict(stem="deep", act="silu", attn="se"),      # B + SE
    "D": dict(stem="deep", act="silu", attn="cbam"),    # B + CBAM
}
