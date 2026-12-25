> **Đây là demo cũ, giữ lại để tham khảo.** Demo dùng khi bảo vệ nằm ở thư mục `../demo_tcf_net/`.

# Ghi chú cho bản demo trong repo

- 4 ảnh trong `anh_mau/` lấy từ bộ Rice Leaf Disease Image Samples (Sethy, Mendeley Data, DOI 10.17632/fwcj7stb8r.1, giấy phép CC BY 4.0), thuộc tập kiểm tra fold 0.
- Ảnh chụp ngoài ruộng dùng ở bước 3–4 của kịch bản (`5_anh_ngoai_ruong.jpg`) **không kèm trong repo** vì chưa rõ nguồn và bản quyền. Có thể thay bằng bất kỳ ảnh lá lúa ngoài ruộng nào; kết quả mong đợi ghi trong `HUONG_DAN.md` chỉ đúng với ảnh của nhóm.
- `ckpt/` là checkpoint fold 0 của notebook `02_cheo_mien_v10` (huấn luyện trộn Sethy + Paddy Doctor). Cách chia fold nằm ở `../splits/sethy_folds_5fold_group.json`.