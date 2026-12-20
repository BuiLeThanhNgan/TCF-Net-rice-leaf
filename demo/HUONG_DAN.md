# Demo TCF-Net chạy trên CPU laptop

Demo chạy hoàn toàn trên máy tính: không cần Kaggle, không cần GPU, sau lần cài đầu không cần mạng.
Mô hình mặc định là cấu hình khuyến nghị **EfficientViT-B0 + RobustAug**, bật sẵn **ENH-lite**.

## Thư mục gồm

| Tệp | Là gì |
|---|---|
| `app.py` | Ứng dụng Gradio (3 thẻ: Nhận dạng, So sánh mô hình, Về đồ án) |
| `ckpt/` | Checkpoint fold 0 từ notebook v10: EfficientViT-B0 + RobustAug, TCF-MNv4-lite-R, MobileNetV4-S + RobustAug. Cả ba **huấn luyện trộn Sethy + Paddy Doctor** (hậu tố `_S_P_`) |
| `enhancer_thresholds.json` | Ngưỡng ENH hiệu chuẩn trên 500 ảnh sạch (từ v10) |
| `anh_mau/` | Có sẵn 5 ảnh: 4 ảnh Sethy lấy từ tập kiểm tra fold 0 (mỗi bệnh 1 ảnh, mô hình chưa thấy khi học) và `5_anh_ngoai_ruong.jpg` (chính là file "ảnh lá lúa bệnh.jpg") |
| `tao_anh_mau.py` | Script đã dùng để lấy 4 ảnh Sethy (không cần chạy lại; giải nén file 7z bên trong khá chậm, 10–15 phút) |
| `CHAY_DEMO.bat` | Bấm đúp để cài (lần đầu) và chạy demo trên Windows |

Muốn thêm TCF-MNv4-R bản đầy đủ: chép `TCF-MNv4-R__f0.pt` từ `outputs_v5/ckpt` (trong v5.zip) vào `ckpt/`, demo tự nhận.

## Cài và chạy (Windows)

1. Cần Python 3.10–3.12 (python.org, khi cài tick "Add python.exe to PATH").
2. Bấm đúp `CHAY_DEMO.bat`. Lần đầu tải khoảng 1 GB thư viện (cần mạng, 5–10 phút); các lần sau mở ngay.
3. Trình duyệt tự mở `http://127.0.0.1:7860`. Đóng cửa sổ đen để tắt demo.
4. Ảnh mẫu đã có sẵn trong `anh_mau/`, không cần tạo.

**Làm xo## Mô hình trong demo khác bảng báo cáo ở điểm nào

Bảng chính của báo cáo (25 lượt) là mô hình **chỉ học Sethy**. Demo dùng bản **học trộn Sethy + Paddy Doctor** ở fold 0 (mục 4.7). Macro F1 của bản trộn, 5 fold: EfficientViT-B0 + RA 96,5% trên Sethy và 96,8% trên Paddy; TCF-MNv4-lite-R 95,7% và 93,6%; MobileNetV4-S + RA 93,8% và 82,3%. Thẻ "Về đồ án" có bảng này.

Nếu thầy hỏi, Long trả lời: *"Mô hình trong demo là bản huấn luyện trộn Sethy và Paddy Doctor ở fold 0, nên nhận được cả ảnh chụp ngoài ruộng. Số trong bảng báo cáo là bản chỉ học Sethy. Bản trộn vẫn chưa khái quát sang miền thứ ba: trên RiceLeafBD chỉ đạt 44–50%."*

## Kịch bản demo (khoảng 2–3 phút, người nói: Long)

Số trong bảng dưới là kết quả mình chạy thử với đúng 3 checkpoint này (độ tin cậy giữ nguyên trên máy khác; thời gian thì tùy máy).

| Bước | Thao tác | Kết quả mong đợi | Lời nói |
|---|---|---|---|
| 1 | Ảnh mẫu `4_Tungro`, "Làm hỏng ảnh: Không", mô hình EfficientViT-B0 | **Tungro 92,7%**, Grad-CAM trên vùng lá vàng | "Đây là ảnh trong tập kiểm tra, mô hình chưa thấy khi học. Mô hình khuyến nghị nhận đúng Tungro, mất vài chục mili giây trên CPU laptop. Grad-CAM cho thấy mô hình nhìn vào vùng lá vàng." |
| 2 | Ảnh `1_Bacterialblight`, "Nhiễu Gauss" mức 3; chọn "Không xử lý" rồi "ENH-lite" | Không xử lý: **Bạc lá 65%**, hiện khung đỏ nhắc chụp lại. ENH-lite: dòng "khử nhiễu NLM", **Bạc lá 91%** | "Thêm nhiễu mạnh như ảnh điện thoại rẻ chụp thiếu sáng: mô hình vẫn đúng nhưng không chắc, nên ứng dụng nhắc chụp lại. Bật ENH-lite, mô-đun tự đo thấy nhiễu và khử nhiễu, độ tin cậy lên 91%." |
| 3 | Ảnh `5_anh_ngoai_ruong`, "Làm hỏng ảnh: Không" | Cả 3 mô hình ra **Bạc lá**: EffViT 77,7%, TCF-lite 88,9%, MNv4 38,4% (MNv4 hiện khung đỏ nhắc chụp lại) | "Ảnh chụp ngoài ruộng, có vết vàng nâu chạy dọc mép lá. Hai mô hình mạnh nhận là bạc lá với độ tin cậy cao. MobileNetV4 chỉ được 38% nên ứng dụng nhắc chụp lại." |
| 4 | Ảnh ruộng, "Tối" mức 3, sang thẻ **So sánh mô hình**; bấm "Không xử lý" rồi "ENH-lite" | Không xử lý: cả 3 **sai** (EffViT Đạo ôn 61,2%, TCF-lite Đốm nâu 42,9%, MNv4 Đốm nâu 31,5%). ENH-lite: EffViT **Bạc lá** 67,8%, TCF-lite **Bạc lá** 81,6%, MNv4 vẫn sai (Đạo ôn 40,1%) | "Ảnh quá tối thì cả ba mô hình đoán sai, có mô hình sai mà độ tin cậy vẫn tới 61%. Bật ENH-lite để cân bằng sáng trước khi dự đoán thì EfficientViT và TCF lại nhận ra bạc lá. Vì vậy nhóm khuyến nghị EfficientViT-B0 kèm ENH-lite." |

Phương án dự phòng cho bước 4 (dùng ảnh Sethy): ảnh `4_Tungro`, "Tối" mức 3, thẻ So sánh. Không xử lý: EffViT Tungro 88%, TCF-lite **sai** (Đạo ôn 47%), MNv4 Tungro 46%. ENH-lite: cả ba đúng (88%, 92%, 77%).

**Ảnh nên tránh khi demo trực tiếp:** `3_Brownspot`. Trên ảnh sạch, EffViT nhận đúng đốm nâu nhưng chỉ 66%, còn TCF-lite và MNv4 nhận nhầm thành bạc lá. Nếu bị hỏi, trả lời thẳng: "Đây là một ảnh khó; trên từng ảnh riêng lẻ mô hình vẫn có thể nhầm, kết luận của nhóm dựa trên đánh giá 5 fold." Ảnh `2_Blast` sạch cũng chỉ được 55% với EffViT, nên không dùng ảnh này ở bước 1.

Lưu ý khi nói bước 3–4: nhãn thật của ảnh ruộng chưa có chuyên gia xác nhận; chỉ nói "giống bạc lá", "các mô hình đều nhận là bạc lá". Nếu bị hỏi vì sao mô hình nhận được ảnh ruộng: vì bản demo đã học thêm Paddy Doctor (xem mục trên).

 vì vậy nhóm không khuyến nghị dùng cho ảnh ruộng khi chưa có dữ liệu ruộng."

## Dự phòng

- Quay màn hình 4 bước trên (Windows: phím Win + Alt + R với Xbox Game Bar, hoặc Win + Shift + S → ghi hình), lưu video vào USB và chèn vào slide demo.
- Thời gian trong demo đo trên CPU laptop, khác số đo điện thoại trong báo cáo (Bảng 4.14a); nếu được hỏi, trả lời theo bảng đó.
