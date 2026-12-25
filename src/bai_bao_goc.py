"""Cài đặt lại mô hình bài báo gốc: MCLBP + Color Correlogram + SVM tuyến tính.

Alsakar, Sakr & Elmogy (2024), Scientific Reports 14, 30601, doi 10.1038/s41598-024-81143-1.

Cách dùng:
    python src/bai_bao_goc.py <thư_mục_bộ_Sethy> --chia cum --ban ngan
    --chia  cum         5 fold theo cụm ảnh gần trùng (thí nghiệm chính)
            ngau_nhien  5 fold ngẫu nhiên như bài báo
            loai_trung  5 fold theo cụm, đã xóa ảnh trùng y hệt (SHA-256)
    --ban   ngan        LBP đều 10 cột mỗi ô, 1.906 chiều, LinearSVC (phần đặc trưng TCF-Net dùng lại)
            day_du      LBP đều 59 cột mỗi ô, SVM tuyến tính một-với-tất-cả, theo công thức của bài báo

Kết quả: accuracy, precision, recall, F1 trên ảnh rõ và accuracy trung bình trên 12 điều kiện
nhòe, nhiễu (4 kiểu × 3 mức, 400 ảnh kiểm tra mỗi fold). Chỉ cần CPU.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse, hashlib, json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from anh_xau import corrupt
from dac_trung import eval_view, feat_correlogram, handcrafted

SPLITS = Path(__file__).resolve().parents[1] / "splits"
CLASSES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
XAU = [(k, m) for k in ("Nhiễu Gauss", "Nhiễu muối tiêu*", "Nhòe Gauss", "Nhòe chuyển động*") for m in (1, 2, 3)]


def dac_trung_day_du(im):
    """Biến đổi log, LBP đều 59 cột trên từng kênh màu ở 5 mức chia ô, nối Color Correlogram."""
    g = np.round(255 * np.log1p(im.astype(np.float32) / 255) / np.log(2)).astype(np.uint8)
    out = []
    for c in range(3):
        lbp = local_binary_pattern(g[..., c], 8, 1, method="nri_uniform").astype(np.int64)
        H, W = lbp.shape
        for L in range(1, 6):
            y, x = np.linspace(0, H, L + 1, dtype=int), np.linspace(0, W, L + 1, dtype=int)
            for i in range(L):
                for j in range(L):
                    o = lbp[y[i]:y[i + 1], x[j]:x[j + 1]]
                    out.append(np.bincount(o.ravel(), minlength=59) / o.size)
    return np.concatenate(out + [feat_correlogram(g)]).astype(np.float32)


DAC_TRUNG = {"ngan": handcrafted, "day_du": dac_trung_day_du}


def doc_anh(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return eval_view(cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA))


def anh_ro(t):
    path, ban = t
    cv2.setNumThreads(1)
    return DAC_TRUNG[ban](doc_anh(path))


def anh_suy_giam(t):
    j, path, ban = t
    cv2.setNumThreads(1)
    im = doc_anh(path)   # hạt giống nhiễu tính theo thứ tự ảnh trong từng fold
    return np.stack([DAC_TRUNG[ban](corrupt(im, k, m, 1000 + j % 400)) for k, m in XAU])


class SVMMotVoiTatCa:
    """SVM tuyến tính (hinge) một-với-tất-cả, tính qua ma trận kernel vì số chiều lớn hơn số ảnh."""
    def __init__(self, C):
        self.C = C

    def fit(self, X, y):
        self.X = X
        K = X @ X.T / X.shape[1]
        self.m = [SVC(C=self.C, kernel="precomputed", class_weight="balanced").fit(K, (y == c).astype(int))
                  for c in range(len(CLASSES))]
        return self

    def predict(self, Z):
        K = Z @ self.X.T / self.X.shape[1]
        return np.stack([m.decision_function(K) for m in self.m], 1).argmax(1)


def tao_svm(ban, C):
    if ban == "day_du":
        return SVMMotVoiTatCa(C)
    return LinearSVC(C=C, class_weight="balanced", dual=False, max_iter=2000, tol=1e-3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("du_lieu", help="thư mục chứa 4 thư mục lớp")
    ap.add_argument("--chia", choices=["cum", "ngau_nhien", "loai_trung"], default="cum")
    ap.add_argument("--ban", choices=["ngan", "day_du"], default="ngan")
    ap.add_argument("--C", type=float, nargs="+", help="các giá trị C để chọn trên tập kiểm định")
    ap.add_argument("--ra", default=None, help="file CSV kết quả")
    a = ap.parse_args()
    ds_C = a.C or [.01, .1, 1, 10] + ([100] if a.ban == "day_du" else [])

    N = pd.read_csv(SPLITS / "sethy_nhom_v2.csv")
    folds = json.load(open(SPLITS / "sethy_folds_5fold_group_v2.json"))
    files = [Path(a.du_lieu) / f for f in N.file]
    thieu = [f for f in files if not f.exists()]
    if thieu:
        raise SystemExit(f"Thiếu {len(thieu)} ảnh, ví dụ {thieu[0]}. Kiểm tra lại thư mục bộ dữ liệu.")
    Y = N.label.map({c: i for i, c in enumerate(CLASSES)}).values

    sub = [(j, int(i)) for j, i in enumerate(
        i for k, f in enumerate(folds) for i in np.random.default_rng(k).choice(np.array(f[2]), 400, replace=False))]
    idx_xau = np.array([i for _, i in sub])
    print("Trích đặc trưng...", flush=True)
    with Pool() as p:
        A = np.stack(p.map(anh_ro, [(f, a.ban) for f in files], 32))
        B = np.stack(p.map(anh_suy_giam, [(j, files[i], a.ban) for j, i in sub], 8))

    chia = []
    if a.chia == "ngau_nhien":
        for tv, te in StratifiedKFold(5, shuffle=True, random_state=42).split(A, Y):
            tr, va = train_test_split(tv, test_size=.2, stratify=Y[tv], random_state=42)
            chia.append((tr, va, te, np.where(np.isin(idx_xau, te))[0]))
    else:
        giu = np.ones(len(N), bool)
        if a.chia == "loai_trung":
            giu = ~pd.Series([hashlib.sha256(f.read_bytes()).hexdigest() for f in files]).duplicated().values
            print("Sau khi xóa ảnh trùng còn", giu.sum(), "ảnh", flush=True)
        for k, f in enumerate(folds):
            tr, va, te = [np.array(q)[giu[np.array(q)]] for q in f]
            jj = np.arange(400 * k, 400 * k + 400)
            chia.append((tr, va, te, jj[giu[idx_xau[jj]]]))

    R = []
    for k, (tr, va, te, jj) in enumerate(chia):
        sc = StandardScaler().fit(A[tr])
        X, V = sc.transform(A[tr]), sc.transform(A[va])
        C = -max((f1_score(Y[va], tao_svm(a.ban, c).fit(X, Y[tr]).predict(V), average="macro"), -c) for c in ds_C)[1]
        tv = np.concatenate([tr, va])
        sc = StandardScaler().fit(A[tv])
        m = tao_svm(a.ban, C).fit(sc.transform(A[tv]), Y[tv])
        p, y = m.predict(sc.transform(A[te])), Y[te]
        xau = np.mean([(m.predict(sc.transform(B[jj, q])) == Y[idx_xau[jj]]).mean() for q in range(len(XAU))])
        R.append(dict(chia=a.chia, ban=a.ban, fold=k, C=C, acc=accuracy_score(y, p),
                      precision=precision_score(y, p, average="macro"), recall=recall_score(y, p, average="macro"),
                      f1=f1_score(y, p, average="macro"), acc_nhoe_nhieu=float(xau)))
        print(R[-1], flush=True)
    R = pd.DataFrame(R)
    print((100 * R[["acc", "precision", "recall", "f1", "acc_nhoe_nhieu"]].mean()).round(1).to_string())
    if a.ra:
        R.to_csv(a.ra, index=False)


if __name__ == "__main__":
    main()
