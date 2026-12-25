# Nhận dạng bệnh lá lúa trên ảnh suy giảm theo mô hình TCF-Net

Mã nguồn, cách chia dữ liệu và kết quả của đồ án học phần Thị giác máy tính và nhận dạng mẫu, Trường Đại học Công Thương TP.HCM (HUIT).

- Nhóm: Bùi Lê Thanh Ngân (nhóm trưởng), Nguyễn Đức Huy, Nguyễn Thành Long
- Giảng viên hướng dẫn: TS. Phùng Thế Bảo
- Bài báo gốc: Alsakar, Sakr & Elmogy (2024), *Scientific Reports* 14, 30601, [doi 10.1038/s41598-024-81143-1](https://doi.org/10.1038/s41598-024-81143-1)

## Dữ liệu

Bộ **Rice Leaf Disease Image Samples** (Sethy, 2020), 5.932 ảnh, 4 bệnh, giấy phép CC BY 4.0:
**https://data.mendeley.com/datasets/fwcj7stb8r/1**

Ảnh gốc tải tại link trên, không chép lại vào kho này. Kho có sẵn mọi thứ để dựng lại đúng dữ liệu thí nghiệm:

| File | Nội dung |
| --- | --- |
| `splits/sethy_folds_5fold_group_v2.json` | Cách chia chính: 5 fold theo 341 cụm ảnh gần trùng |
| `splits/sethy_nhom_v2.csv` | Tên ảnh, mã cụm, fold kiểm tra |
| `splits/sethy_sha256_md5.csv` | Mã SHA-256 và MD5 của từng ảnh; cột `giu_lai` đánh dấu 4.794 ảnh giữ lại và 1.138 bản sao bị loại |
| `splits/sethy_folds_loai_trung.json` | Cách chia sau khi loại ảnh trùng |
| `splits/sethy_folds_ngau_nhien.json` | Cách chia ngẫu nhiên như bài báo gốc |

## TCF-Net

Mạng MobileNetV4-Conv-Small (1.280 chiều) chạy song song với nhánh đặc trưng kết cấu và màu của bài báo gốc (MCLBP + Color Correlogram, 1.906 chiều, nén còn 256). Hai nhánh được ghép và học chung. Khi huấn luyện, ảnh được làm xấu bằng RobustAug và đặc trưng thủ công được tính lại trên chính ảnh đó. Mô hình có khoảng 2,99 triệu tham số.

## Kết quả chính

Accuracy (%), 5 fold. "Nhòe, nhiễu" là trung bình 12 điều kiện: 4 kiểu × 3 mức.

**Cùng cách chia theo cụm.** Các mô hình học sâu chạy 3 seed; mô hình gốc không phụ thuộc seed.

| Mô hình | Ảnh rõ | Nhòe, nhiễu |
| --- | --- | --- |
| Bài báo gốc, bản ngắn | 78,9 | 49,8 |
| Bài báo gốc, bản ngắn + RobustAug | 76,9 | 70,8 |
| MobileNetV4-S + RobustAug | 90,1 | 85,0 |
| MobileNetV4-S + RobustAug + dropout | 93,9 | 91,9 |
| **TCF-Net** | **93,4** | **90,8** |

**Ba cách xử lý dữ liệu.** Bài báo gốc ở đây là bản đầy đủ đặc trưng.

| Cách xử lý | Bài báo gốc: ảnh rõ / nhòe, nhiễu | TCF-Net: ảnh rõ / nhòe, nhiễu |
| --- | --- | --- |
| Chia ngẫu nhiên như bài báo | 99,5 / 61,2 | 99,97 / 97,7 |
| Chia theo cụm (chính) | 82,0 / 53,5 | 93,4 / 90,8 |
| Loại ảnh trùng, chia theo cụm | 83,1 / 53,5 | 94,3 / 92,2 |

Giới hạn: ảnh suy giảm được tạo bằng phần mềm từ một bộ dữ liệu; TCF-Net chưa tốt hơn MobileNetV4-S có thêm dropout, nên chưa chứng minh được đóng góp riêng của nhánh kết cấu và màu; ảnh rất tối vẫn khó.

## Cấu trúc kho

| Thư mục | Nội dung |
| --- | --- |
| `src/` | Mô hình bài báo gốc cài đặt lại (`bai_bao_goc.py`), đặc trưng thủ công, các phép làm xấu ảnh |
| `notebooks/chinh_thuc/` | Notebook huấn luyện TCF-Net và các mô hình đối chứng |
| `results/chinh_thuc/` | Kết quả từng lượt, từng điều kiện và quá trình học |
| `results/chinh_thuc/Bang_ket_qua_chay_thu_TCF_Net.xlsx` | Bảng tổng hợp mọi lần chạy |
| `splits/` | Các cách chia dữ liệu |
| `demo_tcf_net/` | Ứng dụng demo chạy trên máy tính, kèm mô hình và ảnh mẫu |
| `tools/` | Kiểm tra ảnh trùng giữa các tập, xuất ONNX, đo độ trễ trên điện thoại |
| Các file nằm trực tiếp trong `notebooks/`, `results/` và thư mục `demo/` | Thí nghiệm khảo sát và demo trước đó, phần lớn dùng cách chia cũ (v1); không dùng cho bảng kết quả ở trên |

## Notebook và file kết quả

Các notebook dưới đây nằm trong `notebooks/chinh_thuc/`, riêng `R3_H_v3_*` nằm trong `notebooks/`.

| Notebook | Nội dung | Kết quả trong `results/chinh_thuc/` |
| --- | --- | --- |
| `R4_*` | TCF-Net, MobileNetV4-S, đối chứng dropout; seed 42, 43, 44 | `R4_mo_hinh_chinh_*.csv` |
| `R3_G_*` | So với EfficientViT-B0 và DeiT-Tiny (1 seed) | `R3G_mo_hinh_nhe_*.csv` |
| `R5_*` | Bản mở rộng TCF-Net v2 và đối chứng học nhất quán | `R5_TCF_v2_*.csv` |
| `R6_*` | TCF-Net trên cách chia ngẫu nhiên | `R6_chia_ngau_nhien_*.csv` |
| `R7_*` | TCF-Net sau khi loại ảnh trùng (SHA-256, MD5) | `R7_loai_anh_trung_*.csv` |
| `R3_H_v3_*` | Kiểm tra ảnh xoay, lật bị trùng giữa các tập | `results/kiem_toan_*.csv` |

Mô hình bài báo gốc nằm trong các file `bai_goc_*.csv`. Trong `R5_TCF_v2_*.csv`, vài lượt được hai người cùng chạy (cột `nguon`); báo cáo lấy dòng xuất hiện trước.

## Chạy lại

**Huấn luyện TCF-Net.** Mở notebook `R4_*` trong `notebooks/chinh_thuc/` trên Kaggle, chọn GPU T4, thêm bộ ảnh Sethy làm Input rồi chọn Save & Run All. Đầu ra của notebook đã xóa cho gọn.

**Mô hình bài báo gốc** (chỉ cần CPU):

```
pip install -r requirements.txt
python src/bai_bao_goc.py <thư_mục_bộ_Sethy> --chia cum --ban ngan
python src/bai_bao_goc.py <thư_mục_bộ_Sethy> --chia loai_trung --ban day_du
```

Đã chạy lại để kiểm tra: lệnh thứ hai ra 83,1 / 53,5, trùng với báo cáo; lệnh thứ nhất ra 79,0 trên ảnh rõ, lệch 0,1 điểm.

`<thư_mục_bộ_Sethy>` là thư mục chứa 4 thư mục `Bacterialblight`, `Blast`, `Brownspot`, `Tungro`.

**Demo.** Windows, Python 3.12–3.14: tải kho về, bấm đúp `demo_tcf_net/CHAY_DEMO.bat`. Lần đầu cần mạng để cài thư viện, các lần sau chạy không cần mạng. Mô hình trong demo là bản TCF-Net rút gọn (huấn luyện trộn Sethy và Paddy Doctor), dùng để minh họa, không phải mô hình cho các số liệu ở trên.
