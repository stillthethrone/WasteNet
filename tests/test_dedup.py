import numpy as np
import pytest
from PIL import Image, ImageOps

from wastenet.data.dedup import (
    NCC_MARGIN,
    NCC_NEAR_PHASH,
    NCC_WEAK_COS,
    NCC_WEAK_MARGIN,
    connected_components,
    decide_links,
    flip_cos,
    flip_phash,
    hamming,
    hamming_pairs,
    knn_pairs,
    ncc_margin_needed,
    ncc_score,
    neighbors,
)


def _texture(seed: int, size: int = 256) -> Image.Image:
    """Ảnh có cấu trúc nhiều tần số (không phải nhiễu trắng) để giống ảnh thật."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    base = Image.fromarray(small).resize((size, size), Image.BICUBIC)
    detail = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    detail = Image.fromarray(detail).resize((size, size), Image.BICUBIC)
    return Image.blend(base, detail, 0.4)


def test_hamming_matches_python_popcount():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2**63, 50, dtype=np.uint64)
    b = rng.integers(0, 2**63, 50, dtype=np.uint64)
    expect = [bin(int(x) ^ int(y)).count("1") for x, y in zip(a, b, strict=True)]
    assert hamming(a, b).tolist() == expect
    assert hamming(a[:, None], b[None, :]).shape == (50, 50)


def test_hamming_pairs_and_flip():
    h = np.array([0b0, 0b1, 0b111, 2**63 | 0b11], dtype=np.uint64)
    pairs = hamming_pairs(h, h, max_dist=1, symmetric=True)
    assert sorted(zip(pairs.i, pairs.j, strict=True)) == [(0, 1)]
    hf = np.array([0b111, 0b0, 0b0, 0b0], dtype=np.uint64)  # "ảnh lật" của 0 giống ảnh 2
    d = flip_phash(np.array([0]), np.array([2]), h, hf)
    assert d.tolist() == [0]


def test_knn_and_flip_cos():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(20, 8)).astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    ff = f[::-1].copy()  # ảnh lật của i giống ảnh 19 - i
    pairs = knn_pairs(f, ff, thr=0.999, k=3)
    assert (0, 19) in set(zip(pairs.i, pairs.j, strict=True))
    assert flip_cos(np.array([0]), np.array([19]), f, ff)[0] == pytest.approx(1.0, abs=1e-5)


def test_connected_components_is_transitive_and_stable():
    lab = connected_components(6, [0, 1, 4], [1, 2, 5])
    assert lab.tolist() == [0, 0, 0, 3, 4, 4]


def test_neighbors_ranks():
    f = np.eye(4, dtype=np.float32)[[0, 0, 1, 1, 2]] + np.linspace(0, 0.01, 5)[:, None]
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    idx, val = neighbors(f, f, np.array([0, 2]), ranks=[1])
    assert idx[:, 0].tolist() == [1, 3]
    assert np.all(val[:, 0] > 0.99)


def test_link_rule_uses_background():
    cos = np.array([0.95, 0.95, 0.85, 0.85, 0.85, 0.99])
    ncc = np.array([np.nan, np.nan, 0.95, 0.95, 0.98, np.nan])
    bg_cos = np.array([0.80, 0.93, 0.50, 0.50, 0.50, 0.98])
    bg_ncc = np.array([np.nan, np.nan, 0.50, 0.90, 0.95, np.nan])
    link, ev = decide_links(cos, ncc, bg_cos, bg_ncc)
    # 0: nổi bật so với nền; 1: không nổi bật (ảnh sản phẩm trơn); 2: NCC nổi bật; 3: NCC không nổi bật;
    # 4: NCC rất cao; 5: cos rất cao
    assert link.tolist() == [True, False, True, False, True, True]
    assert ev.tolist() == ["content", "", "pixel", "", "pixel", "content"]


def test_weak_cosine_needs_a_larger_margin():
    assert NCC_MARGIN < NCC_WEAK_MARGIN
    low = NCC_WEAK_COS - 0.15
    cos = np.array([low, low, NCC_WEAK_COS, low, low])
    phash = np.array([30, 30, 30, NCC_NEAR_PHASH, np.nan])
    assert ncc_margin_needed(cos, phash).tolist() == [NCC_WEAK_MARGIN, NCC_WEAK_MARGIN, NCC_MARGIN, NCC_MARGIN,
                                                      NCC_WEAK_MARGIN]
    # cùng NCC 0,95, cos thấp: nổi 0,35 thì nối (ảnh ghép, ảnh cắt); nổi 0,20 thì không (sản phẩm trơn trông
    # giống nhau), trừ khi cos đã >= NCC_WEAK_COS hoặc pHash rất gần (watermark lớn đè lên vật thể)
    bg = np.array([0.60, 0.75, 0.75, 0.75, 0.75])
    link, ev = decide_links(cos, np.full(5, 0.95), np.full(5, 0.5), bg, phash)
    assert link.tolist() == [True, False, True, True, False]
    assert ev.tolist() == ["pixel", "", "pixel", "pixel", ""]
    # không có pHash thì cặp 3 cũng như cặp 1
    assert not decide_links(cos[3:4], [0.95], [0.5], bg[3:4])[0][0]
    # nhận cả số đơn lẻ
    assert bool(decide_links(NCC_WEAK_COS, 0.95, 0.5, 0.75)[0])
    assert not bool(decide_links(low, 0.95, 0.5, 0.75)[0])


def test_ncc_detects_crop_watermark_and_flip():
    img = _texture(0)
    # cắt 75% rồi phóng lại cỡ cũ, thêm thanh watermark 10% ở đáy (co lệch trục)
    crop = img.crop((40, 20, 232, 212)).resize((256, 230), Image.BILINEAR)
    marked = Image.new("RGB", (256, 256), (20, 60, 120))
    marked.paste(crop, (0, 0))
    assert ncc_score(img, marked) > 0.92
    assert ncc_score(img, ImageOps.mirror(img)) > 0.97
    assert ncc_score(img, _texture(1)) < 0.6
