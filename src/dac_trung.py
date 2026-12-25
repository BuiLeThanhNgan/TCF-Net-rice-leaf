"""Đặc trưng thủ công của bài báo gốc (MCLBP + Color Correlogram), bản rút gọn 1.906 chiều.

Trích nguyên văn từ notebook huấn luyện, dùng chung cho mô hình gốc bản ngắn và TCF-Net.
"""
import cv2
import numpy as np

IMG = 224
from skimage.feature import local_binary_pattern

def log_transform(img):
    return (255 * np.log1p(img.astype(np.float32)) / np.log1p(255.0)).astype(np.uint8)

def feat_mclbp(img, levels=5, P=8, R=1):
    out = []
    for c in range(3):
        lbp = local_binary_pattern(img[..., c], P, R, method="uniform").astype(np.int64)
        H, W = lbp.shape
        for L in range(1, levels + 1):
            ys, xs = np.linspace(0, H, L + 1, dtype=int), np.linspace(0, W, L + 1, dtype=int)
            for i in range(L):
                for j in range(L):
                    blk = lbp[ys[i]:ys[i+1], xs[j]:xs[j+1]]
                    out.append(np.bincount(blk.ravel(), minlength=P + 2)[:P + 2] / max(blk.size, 1))
    return np.concatenate(out).astype(np.float32)

def feat_correlogram(img, levels=4, dists=(1, 3, 5, 7)):
    q = (img // (256 // levels)).astype(np.int32)
    idx = q[..., 0] * levels * levels + q[..., 1] * levels + q[..., 2]; K = levels ** 3; out = []
    for d in dists:
        same, total = np.zeros(K), np.zeros(K)
        for a, b in [(idx[:, :-d], idx[:, d:]), (idx[:-d, :], idx[d:, :])]:
            total += np.bincount(a.ravel(), minlength=K); same += np.bincount(a[a == b], minlength=K)
        out.append(same / np.maximum(total, 1))
    return np.concatenate(out).astype(np.float32)

def handcrafted(img224):
    im = log_transform(img224)
    return np.concatenate([feat_mclbp(im), feat_correlogram(im)])
HAND_DIM = 1906

def eval_view(img):
    return cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA) if img.shape[0] != IMG else img
