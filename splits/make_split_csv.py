"""Tạo bảng chia fold (tên file ảnh -> fold, vai trò) từ sethy_folds_5fold_group.json.

Cách dùng:  python make_split_csv.py <thư mục bộ Sethy> [đầu ra.csv] [file chia fold]
File chia fold mặc định là sethy_folds_5fold_group.json (v1); dùng sethy_folds_5fold_group_v2.json cho Sethy-G v2.
Thư mục bộ Sethy chứa 4 thư mục lớp: Bacterialblight, Blast, Brownspot, Tungro
(Rice Leaf Disease Image Samples, Mendeley Data, DOI 10.17632/fwcj7stb8r.1).

Chỉ số trong file JSON trỏ vào danh sách ảnh được dựng đúng như trong notebook:
lần lượt từng lớp theo thứ tự trên, trong mỗi lớp các ảnh sắp xếp theo đường dẫn.
"""
import csv, json, sys
from pathlib import Path

CLASSES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("sethy_folds.csv")
    split = sys.argv[3] if len(sys.argv) > 3 else "sethy_folds_5fold_group.json"
    paths = [(c, p) for c in CLASSES for p in sorted((root / c).rglob("*"))
             if p.suffix.lower() in IMG_EXTS and not p.name.startswith(".")]
    folds = json.load(open(Path(__file__).with_name(split)))
    n = len(paths)
    assert n == 5932, f"Tìm thấy {n} ảnh, cần 5.932: kiểm tra lại thư mục bộ dữ liệu"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["fold", "vai_tro", "lop", "duong_dan"])
        for k, parts in enumerate(folds):
            for role, idx in zip(["train", "val", "test"], parts):
                for i in idx:
                    c, p = paths[i]; w.writerow([k, role, c, p.relative_to(root).as_posix()])
    print("Đã ghi", out)

if __name__ == "__main__":
    main()
