# Trang đo độ trễ trên điện thoại

Trang `index.html` chạy các mô hình ONNX bằng ONNX Runtime Web 1.20.1 (WebAssembly, 1 luồng, 224 × 224, batch 1; 10 lần khởi động, 50 lần đo; trung vị và p90). `features.js` là bản JavaScript của MCLBP + Color Correlogram, cho kết quả trùng khớp với bản Python của notebook chính.

Chạy lại:
1. Xuất 5 mô hình bằng `../export_onnx.py` (cần `torch`, `timm`, `onnx`, `onnxruntime`); trọng số không ảnh hưởng độ trễ nên dùng trọng số chưa huấn luyện.
2. Chép `ort.wasm.min.js`, `ort-wasm-simd-threaded.wasm`, `ort-wasm-simd-threaded.mjs` từ gói npm `onnxruntime-web@1.20.1` (thư mục `dist/`) vào cạnh `index.html`.
3. Phục vụ thư mục qua HTTP (ví dụ `python -m http.server`), mở trên điện thoại, chọn 5 file `.onnx`, bấm "Bắt đầu đo".

Kết quả đo của nhóm: `../../results/do_tre_dien_thoai.csv` (iPhone 15 Pro Max và Samsung Galaxy A32).
