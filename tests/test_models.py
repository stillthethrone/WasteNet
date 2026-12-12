import math

import pytest
import torch
import torch.nn as nn
import torchvision

from wastenet.models import RUN_PRESETS, WasteNet, build_model, cam_layer, head_parameters


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_run_A_is_exactly_torchvision_resnet18():
    tv = torchvision.models.resnet18(weights=None, num_classes=30)
    a = WasteNet(**RUN_PRESETS["A"])
    assert n_params(a) == n_params(tv) == 11_191_902
    sa, st = a.state_dict(), tv.state_dict()
    assert [v.shape for v in sa.values()] == [v.shape for v in st.values()]
    a.load_state_dict({ka: vt.clone() for ka, vt in zip(sa, st.values(), strict=True)})
    a.eval()
    tv.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(a(x), tv(x))


@pytest.mark.parametrize("run,params", [("P", 11_018_078), ("A", 11_191_902), ("B1", 11_211_134),
                                        ("B", 11_211_134), ("C", 11_300_214), ("D", 11_298_958)])
def test_param_counts(run, params):
    assert n_params(WasteNet(**RUN_PRESETS[run])) == params


@pytest.mark.parametrize("run", list(RUN_PRESETS))
def test_forward_backward_and_initial_loss(run):
    torch.manual_seed(0)
    m = WasteNet(**RUN_PRESETS[run]).train()
    x, y = torch.randn(8, 3, 64, 64), torch.randint(0, 30, (8,))
    out = m(x)
    assert out.shape == (8, 30)
    loss = nn.functional.cross_entropy(out, y)
    assert abs(loss.item() - math.log(30)) < 1.5
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())


def test_build_model_and_helpers():
    cfg = {"arch": "wastenet", "num_classes": 30, "stem": "deep", "act": "silu", "attn": "cbam"}
    m = build_model(cfg)
    assert isinstance(m, WasteNet) and len(head_parameters(m)) == 2
    assert cam_layer(m) is m.blocks[-1]
    e = build_model({"arch": "torchvision_resnet18", "num_classes": 30, "pretrained": False})
    assert e.fc.out_features == 30 and cam_layer(e) is e.layer4[-1]
    with pytest.raises(ValueError):
        build_model({"arch": "vgg"})
    with pytest.raises(ValueError):
        WasteNet(attn="transformer")
