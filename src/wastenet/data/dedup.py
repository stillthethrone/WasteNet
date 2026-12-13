"""Tìm ảnh trùng và gần trùng để gom cụm trước khi chia dữ liệu.

Ba tín hiệu bổ sung cho nhau (đều xét cả ảnh lật ngang):

* pHash 64 bit: nhanh, nhưng chỉ bắt được ảnh giữ gần nguyên bố cục. Ở khoảng cách nhỏ vẫn nối nhầm
  các chai lọ khác nhau có cùng dáng trên nền trắng, nên chỉ dùng để sinh cặp ứng viên (và để nới mức
  nổi bật cho cặp có pHash rất gần: watermark lớn đè lên vật thể có thể kéo cosine CNN xuống 0,55).
* cosine đặc trưng CNN (ResNet-50 ImageNet): bắt ảnh "rất giống nhau" (cùng sản phẩm, cùng buổi
  chụp), cũng là loại ảnh mà ciFAIR (Barz & Denzler, 2020) xếp vào nhóm phải loại khỏi tập test.
  Nhược điểm: nối cả những ảnh sản phẩm khác nhau nhưng đơn giản trên nền trắng.
* khớp điểm ảnh (NCC): lấy vùng giữa của ảnh này dò trên ảnh kia ở nhiều tỉ lệ (0,6-2x), có co
  giãn lệch trục (thanh watermark, viền đen) và lật ngang, trên ảnh đã lọc dải tần (DoG) để bỏ
  thành phần chiếu sáng trơn. Bắt được ảnh bị cắt, thêm watermark, lật, đổi màu khuôn mẫu, ghép vào
  ảnh khác (ảnh pin, collage). Ảnh ghép có cosine CNN với ảnh gốc thấp tới 0,43, nên NCC được tính cho
  mọi cặp ứng viên (pHash gần, hoặc nằm trong các láng giềng CNN gần nhất) chứ không đặt mức sàn cosine:
  mức sàn cũ 0,80 bỏ sót các bản sao loại này.

Ảnh sản phẩm trơn, không có vân bề mặt (cốc xốp trắng, lọ thủy tinh trên nền trắng) giống nhau theo cả
CNN lẫn NCC dù là ảnh khác nhau, nên ngưỡng tuyệt đối sẽ nối chuỗi chúng thành cụm hàng chục ảnh. Vì vậy
điểm của một cặp được so với "nền" của chính hai ảnh đó (chuẩn hoá điểm như trong copy detection):
nền cosine của một ảnh = cosine tới láng giềng thứ 10; nền NCC = trung vị NCC tới các láng giềng hạng
9-11. Các láng giềng này hầu như không phải bản sao. Một cặp chỉ được nối khi nổi bật hẳn so với nền,
trừ khi điểm đã rất cao. Với cosine dưới 0,70 (nội dung tổng thể đã khác nhiều), mức nổi bật phải lớn
hơn: khi xem tay các cặp cos 0,60-0,70, 11 trong 12 bản sao thật (ảnh ghép, ảnh cắt từ cảnh có vân) nổi
trên nền ít nhất 0,34 còn các sản phẩm trơn trông giống nhau chỉ nổi tối đa 0,29. Bản sao còn lại (một khuôn
chai đổi màu, chỉ nổi 0,12) bị quy tắc này bỏ sót. Dưới 0,60, mức 0,30 giữ 9 trong 11 cặp được nối là bản
sao thật. Ở dải 0,70-0,80 hai nhóm không tách được như vậy (khuôn chai đổi màu chỉ
nổi 0,06-0,09) nên vẫn dùng mức 0,08.

Giới hạn: NCC trên ảnh xám đã lọc dải tần chủ yếu so đường viền, nên với sản phẩm trơn hai ảnh khác nhau
vẫn có thể được nối. Nối thừa chỉ làm cụm to hơn, không gây rò rỉ, nên được chấp nhận. Riêng cặp nối
khác nhãn thì không thể tự quyết là "cùng ảnh, nhãn mâu thuẫn" hay "hai vật thể giống nhau": các cặp này
được xem tay (xem wastenet.data.splits).

Quy tắc nối (`LINK_RULE`) được hiệu chỉnh bằng cách xem ảnh ghép các cặp sát ngưỡng trên
Waste-30 Clean; xem reports/data_audit/REPORT.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)

BG_RANK = 10                 # nền cosine: cosine tới láng giềng thứ 10
BG_NCC_RANKS = (9, 10, 11)   # nền NCC: trung vị NCC tới các láng giềng hạng 9-11
LINK_COS, COS_MARGIN, COS_SURE = 0.92, 0.06, 0.97
LINK_NCC, NCC_MARGIN = 0.92, 0.08
NCC_WEAK_COS, NCC_WEAK_MARGIN = 0.70, 0.30   # cos < 0,70: NCC phải nổi trên nền 0,30 ...
NCC_NEAR_PHASH = 8                           # ... trừ khi pHash <= 8
NCC_SURE, NCC_SURE_COS = 0.97, 0.85
LINK_RULE = (
    f"khớp điểm ảnh: NCC >= {LINK_NCC} và NCC - nền >= {NCC_MARGIN} (cặp có cos >= {NCC_WEAK_COS} hoặc pHash "
    f"<= {NCC_NEAR_PHASH}) hoặc >= {NCC_WEAK_MARGIN} (các cặp còn lại); hoặc cos >= {NCC_SURE_COS} và NCC >= "
    f"{NCC_SURE}. Rất giống nhau: (cos >= {LINK_COS} và cos - nền >= {COS_MARGIN}) hoặc cos >= {COS_SURE}. "
    "cos = cosine đặc trưng ResNet-50, NCC = khớp điểm ảnh, đều xét ảnh lật ngang"
)

NCC_SIZE = 96
NCC_TEMPLATE = 0.5
NCC_SCALES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.12, 1.25, 1.4, 1.6, 1.8, 2.0)
NCC_ANISO = (0.9, 1.0, 1.11)


# ----------------------------------------------------------------------------- pHash
def phash_int(im: Image.Image) -> int:
    import imagehash

    return int(str(imagehash.phash(im)), 16)


def hash_array(hexes: Sequence[str]) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Khoảng cách Hamming theo từng phần tử (có broadcast) giữa hai mảng hash uint64."""
    x = np.ascontiguousarray(np.bitwise_xor(a, b), dtype=np.uint64)
    return POP16[x.view(np.uint16)].reshape(*x.shape, 4).sum(-1, dtype=np.int16)


def hamming_pairs(a: np.ndarray, b: np.ndarray, max_dist: int, symmetric: bool,
                  chunk: int = 1024) -> pd.DataFrame:
    """Các cặp (i, j) có hamming(a[i], b[j]) <= max_dist. symmetric=True khi a là b (chỉ giữ i < j)."""
    out = []
    for s in range(0, len(a), chunk):
        d = hamming(a[s:s + chunk, None], b[None, :])
        ii, jj = np.nonzero(d <= max_dist)
        dd = d[ii, jj]
        ii = ii + s
        keep = ii < jj if symmetric else ii != jj
        out.append(pd.DataFrame({"i": ii[keep], "j": jj[keep], "dist": dd[keep]}))
    return pd.concat(out, ignore_index=True)


def flip_phash(i: np.ndarray, j: np.ndarray, h: np.ndarray, hf: np.ndarray) -> np.ndarray:
    """Khoảng cách pHash nhỏ nhất khi cho phép lật ngang một trong hai ảnh."""
    return np.min([hamming(h[i], h[j]), hamming(hf[i], h[j]), hamming(h[i], hf[j])], axis=0)


# ----------------------------------------------------------------------------- đặc trưng CNN
def knn_pairs(f: np.ndarray, ff: np.ndarray, thr: float, k: int = 15, chunk: int = 1024) -> pd.DataFrame:
    """k láng giềng gần nhất theo cosine (f, ff: đặc trưng chuẩn hoá L2 của ảnh và ảnh lật)."""
    out = []
    for s in range(0, len(f), chunk):
        sim = np.maximum(f[s:s + chunk] @ f.T, ff[s:s + chunk] @ f.T)
        rows = np.arange(sim.shape[0])
        sim[rows, s + rows] = -1.0
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        vals = np.take_along_axis(sim, idx, axis=1)
        ii, jj = np.repeat(s + rows, k), idx.ravel()
        keep = vals.ravel() >= thr
        out.append(np.stack([np.minimum(ii[keep], jj[keep]), np.maximum(ii[keep], jj[keep])], 1))
    pairs = np.unique(np.concatenate(out), axis=0)
    return pd.DataFrame(pairs, columns=["i", "j"])


def flip_cos(i: np.ndarray, j: np.ndarray, f: np.ndarray, ff: np.ndarray) -> np.ndarray:
    """Cosine lớn nhất khi cho phép lật ngang một trong hai ảnh."""
    return np.max([(f[i] * f[j]).sum(1), (ff[i] * f[j]).sum(1), (f[i] * ff[j]).sum(1)], axis=0)


def neighbors(f: np.ndarray, ff: np.ndarray, rows: np.ndarray, ranks: Sequence[int],
              chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Chỉ số và cosine của các láng giềng ở hạng `ranks` (1 = gần nhất) của từng ảnh trong `rows`."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(ranks) - 1
    idx = np.empty((len(rows), len(cols)), dtype=np.int64)
    val = np.empty((len(rows), len(cols)), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        sim = np.maximum(f[r] @ f.T, ff[r] @ f.T)
        sim[np.arange(len(r)), r] = -np.inf
        top = np.argpartition(-sim, max(ranks), axis=1)[:, :max(ranks) + 1]
        order = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), axis=1), 1)
        idx[s:s + chunk] = order[:, cols]
        val[s:s + chunk] = np.take_along_axis(sim, idx[s:s + chunk], 1)
    return idx, val


# ----------------------------------------------------------------------------- khớp điểm ảnh
def _band(img: Image.Image, w: int, h: int) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    g = np.asarray(img.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    return gaussian_filter(g, 1.0) - gaussian_filter(g, 4.0)


def _window_sum(a: np.ndarray, h: int, w: int) -> np.ndarray:
    c = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


def ncc_max(img: np.ndarray, tpl: np.ndarray) -> float:
    """Giá trị lớn nhất của tương quan chéo chuẩn hoá khi trượt tpl trên img (như TM_CCOEFF_NORMED)."""
    from scipy.signal import fftconvolve

    th, tw = tpl.shape
    if img.shape[0] < th or img.shape[1] < tw:
        return -1.0
    t = tpl - tpl.mean()
    tn = float(np.sqrt((t * t).sum()))
    if tn < 1e-6:
        return -1.0
    num = fftconvolve(img, t[::-1, ::-1], mode="valid")
    s1 = _window_sum(img, th, tw)
    s2 = _window_sum(img * img, th, tw)
    var = np.maximum(s2 - s1 * s1 / (th * tw), 0.0)
    ok = var > 0.05 * tn * tn          # bỏ các cửa sổ gần như phẳng
    if not ok.any():
        return -1.0
    return float((num[ok] / (tn * np.sqrt(var[ok]))).max())


def _one_way(a: Image.Image, b: Image.Image) -> float:
    """Vùng giữa của a có nằm trong b (ở tỉ lệ, độ lệch trục nào đó, có thể bị lật) không?"""
    fa = _band(a, NCC_SIZE, NCC_SIZE)
    lo, hi = int(NCC_SIZE * (1 - NCC_TEMPLATE) / 2), int(NCC_SIZE * (1 + NCC_TEMPLATE) / 2)
    tpl = fa[lo:hi, lo:hi]
    best = -1.0
    for r in NCC_SCALES:
        for an in NCC_ANISO:
            fb = _band(b, max(8, round(NCC_SIZE * r)), max(8, round(NCC_SIZE * r * an)))
            for t in (tpl, tpl[:, ::-1]):
                best = max(best, ncc_max(fb, np.ascontiguousarray(t)))
    return best


def ncc_score(a: Image.Image, b: Image.Image) -> float:
    """Điểm khớp điểm ảnh của hai ảnh, xét cả hai chiều (a trong b và b trong a)."""
    a, b = a.convert("L"), b.convert("L")
    return max(_one_way(a, b), _one_way(b, a))


def _score_paths(args: tuple[str, str, str]) -> float:
    from wastenet.data.io import load_image

    root, pa, pb = args
    return ncc_score(load_image(Path(root) / pa, short_side=None), load_image(Path(root) / pb, short_side=None))


def ncc_scores(root: Path, pairs: Sequence[tuple[str, str]], workers: int = 8) -> np.ndarray:
    jobs = [(str(root), a, b) for a, b in pairs]
    if workers <= 1:
        return np.array([_score_paths(j) for j in jobs], dtype=np.float32)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return np.array(list(ex.map(_score_paths, jobs, chunksize=16)), dtype=np.float32)


# ----------------------------------------------------------------------------- nối và gom cụm
def ncc_margin_needed(cos, phash=None) -> np.ndarray:
    """Mức NCC phải vượt nền: NCC_MARGIN, hoặc NCC_WEAK_MARGIN khi cosine < NCC_WEAK_COS và pHash > NCC_NEAR_PHASH.

    phash: khoảng cách pHash của cặp (đã xét lật); None hoặc NaN = không gần.
    """
    cos = np.asarray(cos, dtype=float)
    near = np.zeros(cos.shape, dtype=bool) if phash is None else (
        np.nan_to_num(np.asarray(phash, dtype=float), nan=np.inf) <= NCC_NEAR_PHASH)
    return np.where((cos >= NCC_WEAK_COS) | near, NCC_MARGIN, NCC_WEAK_MARGIN)


def decide_links(cos, ncc, bg_cos, bg_ncc, phash=None) -> tuple[np.ndarray, np.ndarray]:
    """Quyết định nối cho từng cặp. Trả về (link, evidence) với evidence là "pixel", "content" hoặc "".

    bg_cos, bg_ncc: nền của cặp = giá trị lớn hơn trong nền của hai ảnh. NaN được coi là chưa có số liệu.
    phash: khoảng cách pHash của cặp (tuỳ chọn), xem ncc_margin_needed.
    """
    cos = np.asarray(cos, dtype=float)
    ncc = np.nan_to_num(np.asarray(ncc, dtype=float), nan=-1.0)
    bg_cos = np.nan_to_num(np.asarray(bg_cos, dtype=float), nan=1.0)
    bg_ncc = np.nan_to_num(np.asarray(bg_ncc, dtype=float), nan=1.0)
    pixel = (((ncc >= LINK_NCC) & (ncc - bg_ncc >= ncc_margin_needed(cos, phash)))
             | ((cos >= NCC_SURE_COS) & (ncc >= NCC_SURE)))
    content = (cos >= COS_SURE) | ((cos >= LINK_COS) & (cos - bg_cos >= COS_MARGIN))
    evidence = np.select([pixel, content], ["pixel", "content"], "")
    return pixel | content, evidence


def connected_components(n: int, i: Sequence[int], j: Sequence[int]) -> np.ndarray:
    """Mã cụm cho n phần tử nối bởi các cạnh (i, j); mã cụm = chỉ số nhỏ nhất trong cụm (ổn định)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc

    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    graph = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    n_comp, lab = cc(graph, directed=False)
    first = np.full(n_comp, n, dtype=np.int64)
    np.minimum.at(first, lab, np.arange(n))
    return first[lab]
