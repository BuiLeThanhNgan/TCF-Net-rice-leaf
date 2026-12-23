"""Kiểm tra ảnh gần trùng kể cả bản xoay/lật giữa tập huấn luyện + kiểm định và tập kiểm tra trên bộ Sethy.

Cách dùng:
    pip install numpy pandas pillow imagehash scikit-learn
    python tools/kiem_tra_ro_ri_xoay_lat.py <thư mục bộ Sethy>

In tỉ lệ ảnh kiểm tra có bản gần trùng (pHash, Hamming <= 4) cho bốn cách chia:
ngẫu nhiên, chia nhóm bằng pHash thông thường, splits/sethy_folds_5fold_group.json (v1)
và splits/sethy_folds_5fold_group_v2.json (v2, Sethy-G v2).

Ba cột chỉ tính theo pHash. Bảng kiểm toán trong báo cáo (results/kiem_toan_tong_hop.csv) chỉ đếm
cặp xoay/lật đã xác minh bằng tương quan điểm ảnh > 0,95, nên với v1 cột xoay/lật ở đó thấp hơn.
Ảnh được đưa về xám 128 x 128 trước khi băm. Đổi bước này làm khoảng cách của vài cặp sát ngưỡng thay đổi.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

CLASSES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = Path(__file__).resolve().parents[1] / "splits"
THR = 4
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hash8(path):
    """pHash 64 bit của ảnh ở 8 hướng (4 góc xoay x có/không lật); hướng 0 là ảnh gốc."""
    im = Image.open(path).convert("L").resize((128, 128))
    out = []
    for r in range(4):
        q = im.rotate(90 * r)
        for v in (q, q.transpose(Image.FLIP_LEFT_RIGHT)):
            out.append(int(str(imagehash.phash(v)), 16))
    return out


def hamming(a, b):
    x = a ^ b
    return POP[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)


def distances(h):
    """UP: khoảng cách pHash thông thường. D: khoảng cách nhỏ nhất qua 8 hướng."""
    n = len(h)
    up, d = np.empty((n, n), np.uint8), np.full((n, n), 255, np.uint8)
    for s in range(0, n, 256):
        up[s:s + 256] = hamming(h[s:s + 256, 0][:, None], h[None, :, 0])
        for k in range(8):
            d[s:s + 256] = np.minimum(d[s:s + 256], hamming(h[s:s + 256, k][:, None], h[None, :, 0]))
    d = np.minimum(d, d.T)
    np.fill_diagonal(up, 255); np.fill_diagonal(d, 255)
    return up, d


def clusters(m, thr=THR):
    p = np.arange(len(m))
    def find(i):
        while p[i] != i:
            p[i] = p[p[i]]; i = p[i]
        return i
    for a, b in zip(*np.where(np.triu(m <= thr, 1))):
        ra, rb = find(a), find(b)
        if ra != rb: p[rb] = ra
    return pd.factorize(np.array([find(i) for i in range(len(m))]))[0]


def main():
    root = Path(sys.argv[1])
    paths = [(c, p) for c in CLASSES for p in sorted((root / c).rglob("*"))
             if p.suffix.lower() in IMG_EXTS and not p.name.startswith(".")]
    n = len(paths)
    assert n == 5932, f"Tìm thấy {n} ảnh, cần 5.932: kiểm tra lại thư mục bộ dữ liệu"
    y = np.array([CLASSES.index(c) for c, _ in paths])
    with ThreadPoolExecutor() as ex:
        h = np.array(list(ex.map(hash8, [p for _, p in paths])), dtype=np.uint64)
    up, d = distances(h)
    g_up, g8 = clusters(up), clusters(d)
    print(f"Số cụm: pHash thông thường {g_up.max() + 1}, xét 8 hướng {g8.max() + 1}")

    zero = np.zeros(n)
    load = lambda f: [(np.r_[a, b], np.array(c)) for a, b, c in json.load(open(SPLITS / f))]
    schemes = {
        "Ngẫu nhiên": list(StratifiedKFold(5, shuffle=True, random_state=42).split(zero, y)),
        "Nhóm, pHash thông thường": list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(zero, y, g_up)),
        "v1": load("sethy_folds_5fold_group.json"),
        "v2 (Sethy-G v2)": load("sethy_folds_5fold_group_v2.json"),
    }
    rows = []
    for name, folds in schemes.items():
        r = []
        for tr, te in folds:
            s = np.ix_(te, tr)
            r.append([(up[s] <= THR).any(1).mean(), ((d[s] <= THR) & (up[s] > THR)).any(1).mean(), (d[s] <= THR).any(1).mean()])
        rows.append([name, *(100 * np.mean(r, 0)).round(1)])
    print(pd.DataFrame(rows, columns=["cách chia", "bản cùng hướng (%)", "bản xoay/lật (%)", "bất kỳ (%)"]).to_string(index=False))


if __name__ == "__main__":
    main()
