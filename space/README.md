---
title: FaceLens
emoji: 🔎
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Đoán tuổi & giới tính từ khuôn mặt, minh bạch và có trách nhiệm
models:
  - TrungTran/faceage_ClientScan
---

# FaceLens

Giao diện web đoán tuổi và giới tính từ khuôn mặt, xây dựng cho **Lab 01 – AI System Design** (lớp 10E1, Nguyễn Hoàng).

- **Demo trực tiếp (HF Static Space):** https://arsaic-facelens.hf.space
- **Mã nguồn:** https://github.com/ArsaicGH/facelens-age-gender
- **Model:** [FaceAge ClientScan](https://huggingface.co/TrungTran/faceage_ClientScan) (DINOv3-ViT-L/16 + CORAL, ONNX CPU)
- **Phát hiện khuôn mặt:** YuNet (OpenCV)

## Vì sao là Static Space?

Từ 2026, Hugging Face chỉ cho phép tạo Space miễn phí với SDK **static** (Gradio/Docker trên CPU Basic cần gói PRO, còn ZeroGPU miễn phí yêu cầu tài khoản trên 30 ngày). Vì vậy:

- **Giao diện** (HTML/CSS/JS, font tự host, ảnh mẫu) được host miễn phí tại Static Space này.
- **API suy luận** (FastAPI + ONNX Runtime + FaceAge ClientScan) chạy trên một service miễn phí của [Leapcell](https://leapcell.io), địa chỉ nằm trong `assets/js/config.js`.
- Ảnh được gửi trực tiếp từ trình duyệt tới API để phân tích trong bộ nhớ, không lưu lại. Không có tài khoản, không quảng cáo, không theo dõi.
- Service miễn phí có thể “ngủ” khi lâu không có người dùng; lần mở đầu tiên có thể chờ vài giây để khởi động. Giao diện hiển thị trạng thái “Đang khởi động” và tự phân tích khi mô hình sẵn sàng.

## Cách dùng

1. Kéo thả ảnh JPG/PNG/WEBP, chọn ảnh từ máy, dán bằng `Ctrl+V`, mở webcam hoặc bấm một ảnh mẫu.
2. FaceLens tìm từng khuôn mặt, vẽ khung và ghi rõ **tuổi ước lượng** cùng **giới tính dự đoán** kèm độ tin cậy.
3. Tải ảnh đã gắn nhãn về máy nếu muốn.

## Lưu ý quan trọng

- Đây là **ước lượng từ ngoại hình**, không phải số đo chính xác. Kết quả có thể lệch vài năm hoặc nhiều hơn với ảnh mờ, thiếu sáng, khuôn mặt nghiêng/bị che.
- Giới tính là dự đoán nhị phân của mô hình, **không phản ánh bản dạng giới**.
- Không dùng để xác minh tuổi, tuyển dụng hay ra quyết định về một người.
- Nếu ảnh không có khuôn mặt, ứng dụng dừng và báo rõ; không đoán bừa trên toàn ảnh.

Chi tiết mã nguồn, kiến trúc, cách chạy local, giấy phép và ghi công: xem [GitHub](https://github.com/ArsaicGH/facelens-age-gender).
