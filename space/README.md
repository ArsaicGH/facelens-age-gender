---
title: FaceLens
emoji: 🔎
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Đoán tuổi & giới tính từ khuôn mặt, minh bạch và có trách nhiệm
models:
  - TrungTran/faceage_ClientScan
---

# FaceLens

Ứng dụng web đoán tuổi và giới tính từ khuôn mặt, xây dựng cho **Lab 01 – AI System Design** (lớp 10E1, Nguyễn Hoàng).

- **Demo trực tiếp:** https://arsaic-facelens.hf.space
- **Mã nguồn:** https://github.com/ArsaicGH/facelens-age-gender
- **Model:** [FaceAge ClientScan](https://huggingface.co/TrungTran/faceage_ClientScan) (DINOv3-ViT-L/16 + CORAL, ONNX CPU)
- **Phát hiện khuôn mặt:** YuNet (OpenCV)

## Cách dùng

1. Kéo thả ảnh JPG/PNG/WEBP, chọn ảnh từ máy, dán bằng `Ctrl+V`, mở webcam hoặc bấm một ảnh mẫu.
2. FaceLens tìm từng khuôn mặt, vẽ khung và ghi rõ **tuổi ước lượng** cùng **giới tính dự đoán** kèm độ tin cậy.
3. Tải ảnh đã gắn nhãn về máy nếu muốn. Ảnh chỉ được xử lý trong bộ nhớ của phiên, không lưu lại.

## Lưu ý quan trọng

- Đây là **ước lượng từ ngoại hình**, không phải số đo chính xác. Kết quả có thể lệch vài năm hoặc nhiều hơn với ảnh mờ, thiếu sáng, khuôn mặt nghiêng/bị che.
- Giới tính là dự đoán nhị phân của mô hình, **không phản ánh bản dạng giới**.
- Không dùng để xác minh tuổi, tuyển dụng hay ra quyết định về một người.
- Nếu ảnh không có khuôn mặt, ứng dụng dừng và báo rõ; không đoán bừa trên toàn ảnh.

## Kỹ thuật

- Backend: FastAPI + ONNX Runtime (CPU) + OpenCV (YuNet) + Pillow.
- Frontend: HTML/CSS/JS thuần, font tự host, không phụ thuộc CDN.
- Mô hình được tải lúc khởi động từ Hugging Face Hub bằng secret `HF_TOKEN` của Space (model có gate).
- Không lưu ảnh, không gửi ảnh tới bên thứ ba.

Chi tiết mã nguồn, kiến trúc, cách chạy local và giấy phép: xem [GitHub](https://github.com/ArsaicGH/facelens-age-gender).
