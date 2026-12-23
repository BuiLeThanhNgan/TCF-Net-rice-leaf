# Nhận dạng bệnh lá lúa trên ảnh suy giảm theo mô hình TCF-Net

Mã nguồn và kết quả của đồ án môn Thị giác máy tính và nhận dạng mẫu, Trường Đại học Công Thương TP.HCM (HUIT).

- Nhóm: Bùi Lê Thanh Ngân (nhóm trưởng), Nguyễn Đức Huy, Nguyễn Thành Long
- Giảng viên hướng dẫn: TS. Phùng Thế Bảo

## Nội dung chính

- **Đánh giá không rò rỉ:** gom ảnh gần trùng bằng pHash (bất biến với xoay, lật; Hamming ≤ 4), chia 5 fold theo nhóm (StratifiedGroupKFold). Bản v1 còn sót một phần ảnh gần trùng; bản sửa là Sethy-G v2, xem mục "Cách chia fold".
- **Mô hình đề xuất TCF-MobileNetV4:** MobileNetV4-Conv-Small ghép với đặc trưng thủ công MCLBP + Correlogram, huấn luyện với RobustAug; mô-đun nâng cao ảnh ENH / ENH-lite khi suy luận.
- **Thí nghiệm đối chứng:** MobileNetV4-S + Dropout và MobileNetV4-S + nhánh nhiễu, 5 seed × 5 fold.
- **So sánh CNN nhẹ và Transformer nhỏ:** DeiT-Tiny, TinyViT-5M, 5 seed × 5 fold.

## Dữ liệu

Dữ liệu không kèm trong kho này; tải từ nguồn gốc:

| Bộ dữ liệu | Nguồn | Dùng cho |
| --- | --- | --- |
| Rice Leaf Disease Image Samples (Sethy) | Mendeley Data, DOI 10.17632/fwcj7stb8r.1 (CC BY 4.0) | Huấn luyện, đánh giá chính |
| Paddy Doctor | https://paddydoc.github.io/ | Chuyển miền, đo rò rỉ |
| RiceLeafBD | xem tài liệu tham khảo trong báo cáo | Chuyển miền, đo rò rỉ |
| Cassava Leaf Disease, Plant Pathology 2020 | Kaggle Competitions | Cây trồng khác |

## Cách chia fold

`splits/sethy_folds_5fold_group.json` là cách chia 5 fold theo nhóm (v1) dùng cho các thí nghiệm chính trên bộ Sethy. Mỗi fold gồm ba danh sách chỉ số: huấn luyện, kiểm định, kiểm tra (cỡ tập kiểm tra: 1.149, 1.227, 1.220, 1.229, 1.107 ảnh).

Để có bảng tên file ảnh theo fold:

```
python splits/make_split_csv.py <thư_mục_bộ_Sethy> sethy_folds.csv
```

### Sethy-G v2: bản sửa ảnh xoay/lật

Gom nhóm bằng pHash thông thường không nhận ra ảnh bị xoay hoặc lật. Sethy-G v2 gom nhóm theo khoảng cách pHash nhỏ nhất qua 8 hướng (4 góc xoay × có/không lật, Hamming ≤ 4), được 341 cụm.

| Cách chia | Bản cùng hướng (% ảnh kiểm tra) | Bản xoay/lật, đã xác minh điểm ảnh (%) | Bất kỳ, theo pHash (%) |
| --- | --- | --- | --- |
| Ngẫu nhiên | 88,2 | 100 | 100 |
| Nhóm, pHash thông thường ≤ 4 | 0,0 | 100 | 100 |
| v1 (`sethy_folds_5fold_group.json`) | 7,1 | 6,7 | 11,5 |
| **Sethy-G v2** (`sethy_folds_5fold_group_v2.json`) | 0,0 | 0,0 | 0,0 |

- `splits/sethy_folds_5fold_group_v2.json`: cùng định dạng với v1; `splits/sethy_nhom_v2.csv`: tên ảnh, mã cụm và fold kiểm tra.
- `tools/kiem_tra_ro_ri_xoay_lat.py <thư_mục_bộ_Sethy>`: kiểm tra lại các cách chia (khoảng 1 phút trên CPU).
- `notebooks/R3_H_v3_kiem_toan_xoay_lat.ipynb`: kiểm tra cùng lỗi này trên các bộ dữ liệu lúa khác.
- `results/kiem_toan_*.csv`: bảng kiểm toán. `results/thong_ke_NB_Holm.csv`: kiểm định lại các so sánh mô hình (t-test hiệu chỉnh Nadeau–Bengio, Holm).

Giới hạn: v2 không còn cặp gần trùng ở ngưỡng 4. Ở ngưỡng 6 còn 14–43 ảnh mỗi fold và ở ngưỡng 8 còn 20–82 ảnh mỗi fold. Các kết quả mô hình trong `results/` (trừ khi ghi khác) được tính trên v1.

Để có bảng tên file ảnh theo v2:

```
python splits/make_split_csv.py <thư_mục_bộ_Sethy> sethy_folds_v2.csv sethy_folds_5fold_group_v2.json
```

## Notebook

Các notebook chạy trên Kaggle (GPU T4). Đầu ra của notebook chính (`01_main_v5`) được các notebook R2 dùng làm Input.

| Notebook | Nội dung |
| --- | --- |
| `01_main_v5_giaidoan1-2` | Phát hiện ảnh gần trùng, chia fold, giai đoạn 1–2: 3 backbone × {gốc, RobustAug, AugMix, TCF-R}, Swin-T, ResNet50, bài báo gốc; độ bền 24 điều kiện; ENH, TENT |
| `02_cheo_mien_v10` | Chuyển miền Sethy → Paddy Doctor, RiceLeafBD |
| `R2_A_*`, `R2_A2_*` | ENH thích nghi, chạy lại phương pháp đã công bố, BN-adapt / TENT |
| `R2_C_TCF_PDC` | TCF-PDC, seed 42–44 |
| `R2_D_mat_do_ro_ri` | Mật độ gần trùng và mức thổi phồng trên các bộ Mendeley |
| `R2_E_*`, `R2_E2_*` | Cây sắn, cây táo; đối chứng dropout |
| `R2_F_*`, `R2_G_*`, `R2_G2_*` | Thí nghiệm đối chứng: nhánh nhiễu, dropout (đủ 5 seed) |
| `R2_H_*` | Táo, TCF so với dropout, seed 43–46 |
| `R2_T1_*`, `R2_T2_*`, `R2_T3_*` | DeiT-Tiny, TinyViT-5M, CNN seed 45–46 |
| `R2_do_tre_CPU` | Đo độ trễ CPU 1 luồng |
| `demo_gradio` | Demo nhận dạng trên Kaggle (bản cũ, cần GPU và mạng) |

Đầu ra (output) của notebook đã được xóa để gọn; chạy lại trên Kaggle để có kết quả.

## Kết quả

Thư mục `results/` chứa bảng kết quả thô của từng lượt chạy (`runs_*.csv`, mỗi dòng là một cặp seed–fold) và các bảng tổng hợp của notebook chính (`v5_*.csv`). Số liệu trong báo cáo được tính từ các file này.

## Cài đặt

```
pip install -r requirements.txt
```


## Thực nghiệm bổ sung (12/2026)

| Nội dung | File | Kết quả |
|---|---|---|
| Ablation đặc trưng thủ công: chỉ MCLBP, chỉ Correlogram, cả hai (LinearSVC, 5 fold theo nhóm, 24 điều kiện suy giảm; chạy trên Colab CPU) | `notebooks/DoAn_ablation_MCLBP_Correlogram.ipynb` | `results/ablation_*.csv` (Bảng 4.11e của báo cáo) |
| Xuất ONNX 5 mô hình (MobileNetV4-S, EfficientViT-B0, phần mạng TCF-MNv4-R, DeiT-Tiny, TinyViT-5M) | `tools/export_onnx.py` | file `.onnx` (không lưu trong repo) |
| Đo độ trễ trên điện thoại thật bằng trình duyệt | `tools/do_tre_dien_thoai/` | `results/do_tre_dien_thoai.csv` (Bảng 4.14a) |
| Demo chạy trên CPU laptop, không cần mạng (EfficientViT-B0 + RobustAug + ENH-lite, TCF-MNv4-lite-R, MobileNetV4-S + RobustAug; checkpoint fold 0, huấn luyện trộn Sethy + Paddy Doctor) | `demo/` | Xem `demo/HUONG_DAN.md` |

## Chạy demo trên máy tính

Demo Gradio chạy hoàn toàn trên CPU, kèm sẵn checkpoint và 4 ảnh mẫu từ tập kiểm tra.

- Windows: cài Python 3.10–3.12, bấm đúp `demo/CHAY_DEMO.bat` (lần đầu tải khoảng 1 GB thư viện).
- Hệ khác:

```
cd demo
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements_demo.txt
python app.py
```

Trình duyệt mở `http://127.0.0.1:7860`. Mỗi ảnh mất khoảng 15–40 ms trên CPU laptop.
