"""Lấy 4 ảnh mẫu (mỗi bệnh 1 ảnh) từ TẬP KIỂM TRA fold 0 của bộ Sethy, để demo dùng ảnh mô hình chưa thấy khi huấn luyện.

Chạy:  python tao_anh_mau.py "đường_dẫn\\rice_leaf.zip"
Ảnh được lưu vào thư mục anh_mau/. Có thể chép thêm ảnh ruộng (vd. 'ảnh lá lúa bệnh.jpg') vào anh_mau/ bằng tay.
"""
import sys, os, json, zipfile, tempfile, shutil
from pathlib import Path
import numpy as np
from PIL import Image
CLASSES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
HERE = Path(__file__).resolve().parent
def unpack(arc, dest):
    if arc.suffix.lower() == ".7z":
        import py7zr
        with py7zr.SevenZipFile(arc, "r") as z: z.extractall(dest)
    else:
        with zipfile.ZipFile(arc) as z: z.extractall(dest)
    for inner in list(Path(dest).rglob("*.zip")) + list(Path(dest).rglob("*.7z")):
        unpack(inner, inner.parent); inner.unlink()
def find_root(root):
    for dp, dns, _ in os.walk(root):
        if len(set(dns) & set(CLASSES)) >= 3: return Path(dp)
if len(sys.argv) < 2: sys.exit('Cách dùng: python tao_anh_mau.py "duong_dan\\rice_leaf.zip"')
tmp = Path(tempfile.mkdtemp())
try:
    unpack(Path(sys.argv[1]), tmp); root = find_root(tmp)
    assert root is not None, "Không thấy 4 thư mục lớp trong file zip"
    paths, ys = [], []
    for k, c in enumerate(CLASSES):        # cùng thứ tự với notebook để chỉ số fold khớp
        for p in sorted((root / c).rglob("*")):
            if p.suffix.lower() in IMG_EXTS and not p.name.startswith("."): paths.append(p); ys.append(k)
    assert len(paths) == 5932, f"Số ảnh {len(paths)} khác 5.932"
    te0 = np.array(json.load(open((HERE / "sethy_folds_5fold_group.json" if (HERE / "sethy_folds_5fold_group.json").exists() else HERE.parent / "splits" / "sethy_folds_5fold_group.json")))[0][2]); ys = np.array(ys)
    out = HERE / "anh_mau"; out.mkdir(exist_ok=True)
    for k, c in enumerate(CLASSES):
        i = int(te0[ys[te0] == k][0]); Image.open(paths[i]).convert("RGB").save(out / f"{k+1}_{c}.png")
        print("Đã lưu", out / f"{k+1}_{c}.png", "← ảnh số", i)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
