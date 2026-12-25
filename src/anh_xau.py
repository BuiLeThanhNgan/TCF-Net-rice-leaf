"""Tạo ảnh suy giảm để chấm (8 kiểu × 3 mức) và RobustAug dùng khi huấn luyện.

Trích nguyên văn từ notebook huấn luyện. Kiểu có dấu * không xuất hiện trong RobustAug.
"""
import cv2
import numpy as np

# ---------- Suy giảm ảnh ----------
def _clip(a): return np.clip(a, 0, 255).astype(np.uint8)
def gauss_noise(img, s, rng): return _clip(img.astype(np.float32) + rng.normal(0, s, img.shape))
def gauss_blur(img, s): return cv2.GaussianBlur(img, (0, 0), s)
def motion_blur(img, k, angle=30):
    ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1
    ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), angle, 1), (k, k)); ker /= ker.sum()
    return cv2.filter2D(img, -1, ker)
def salt_pepper(img, p, rng):
    out = img.copy(); m = rng.random(img.shape[:2])
    out[m < p / 2] = 0; out[m > 1 - p / 2] = 255; return out
def jpeg(img, q):
    _, b = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.cvtColor(cv2.imdecode(b, 1), cv2.COLOR_BGR2RGB)
def brightness(img, f): return _clip(img.astype(np.float32) * f)
def low_res(img, f):
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)

CORRUPTIONS = {   # tên: (hàm, [3 mức], có trong RobustAug?)
    "Nhiễu Gauss":         (lambda im, v, r: gauss_noise(im, v, r), [10, 25, 40], True),
    "Nhòe Gauss":          (lambda im, v, r: gauss_blur(im, v), [1, 2, 3], True),
    "Nén JPEG":            (lambda im, v, r: jpeg(im, v), [30, 15, 8], True),
    "Tối":                 (lambda im, v, r: brightness(im, v), [0.6, 0.4, 0.25], True),
    "Sáng":                (lambda im, v, r: brightness(im, v), [1.4, 1.8, 2.2], True),
    "Nhòe chuyển động*":   (lambda im, v, r: motion_blur(im, v), [7, 11, 15], False),
    "Nhiễu muối tiêu*":    (lambda im, v, r: salt_pepper(im, v, r), [0.02, 0.05, 0.1], False),
    "Độ phân giải thấp*":  (lambda im, v, r: low_res(im, v), [2, 3, 4], False),
}
def corrupt(img, name, sev, seed):
    fn, vals, _ = CORRUPTIONS[name]
    return fn(img, vals[sev - 1], np.random.default_rng(seed))

def robust_aug(img, rng, p=0.6):
    if rng.random() > p: return img
    ops = rng.choice(4, size=rng.integers(1, 3), replace=False)
    for o in ops:
        if o == 0: img = gauss_noise(img, rng.uniform(5, 35), rng)
        elif o == 1: img = gauss_blur(img, rng.uniform(0.5, 2.5))
        elif o == 2: img = jpeg(img, rng.integers(10, 60))
        else:
            f = rng.uniform(0.4, 1.8); c = rng.uniform(0.7, 1.3); m = img.mean()
            img = _clip((img.astype(np.float32) - m) * c + m * f)
    return img
