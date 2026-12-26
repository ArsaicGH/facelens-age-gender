# FaceLens — đoán tuổi & giới tính từ khuôn mặt

> **Lab 01 · AI System Design** — Nguyễn Hoàng, lớp 10E1  
> Ứng dụng web miễn phí, minh bạch và có trách nhiệm: tải ảnh lên hoặc chụp webcam, xem từng khuôn mặt được phát hiện cùng **ước lượng tuổi** và **dự đoán giới tính**.

**Mở ứng dụng (không cần cài đặt):** https://facelens.streamlit.app/  
**Trang giới thiệu (Hugging Face Static Space):** https://huggingface.co/spaces/Arsaic/facelens  
**Mã nguồn:** https://github.com/ArsaicGH/facelens-age-gender

![Giao diện FaceLens khi phân tích ảnh mẫu của đề bài](docs/screenshots/hero.png)

## Điểm nổi bật

- **Phát hiện khuôn mặt trước, dự đoán sau.** YuNet tìm từng khuôn mặt; nếu ảnh không có khuôn mặt, app dừng và báo rõ, **không đoán bừa trên toàn ảnh**.
- **Mô hình mạnh, không huấn luyện lại.** Dùng sẵn [FaceAge ClientScan](https://huggingface.co/TrungTran/faceage_ClientScan) — DINOv3-ViT-L/16 (~307M tham số) với đầu CORAL cho tuổi và softmax 2 lớp cho giới tính — chạy ONNX Runtime fp32 trên CPU.
- **Nhiều khuôn mặt trong một ảnh.** Vẽ khung, đánh số, ghi nhãn tiếng Việt cho tối đa 6 khuôn mặt và trả về kết quả riêng cho từng khuôn mặt.
- **Nhiều cách đưa ảnh vào.** Kéo thả, chọn tệp, dán `Ctrl+V`, chụp webcam hoặc bấm ảnh mẫu. Ảnh được thu nhỏ an toàn phía trình duyệt (tối đa 1600 px, JPEG) trước khi gửi.
- **Trung thực khi trình bày.** Tuổi là ước lượng (không gắn “% tin cậy” giả tạo). Phần trăm tin cậy chỉ dùng cho giới tính và phát hiện khuôn mặt; nếu xác suất giới tính < 65%, app ghi rõ **“chưa chắc chắn”**.
- **Riêng tư.** Ảnh chỉ xử lý trong bộ nhớ của phiên, không ghi xuống đĩa, không lưu log nội dung ảnh, không gửi bên thứ ba. Không có tài khoản, không quảng cáo, không theo dõi.
- **Giao diện tự chủ.** HTML/CSS/JS thuần, font Lora + Be Vietnam Pro + JetBrains Mono tự host, không gọi CDN; hỗ trợ bàn phím, trình đọc màn hình và `prefers-reduced-motion`.
- **Một link công khai cho tất cả.** Bản công khai chạy trên Streamlit Community Cloud: `streamlit_app.py` nhúng nguyên giao diện thành custom component toàn trang và chạy suy luận ngay trong tiến trình Python (không cần API server riêng, không cần cài đặt gì ở người dùng).

## Ảnh chụp màn hình thật

| Hình 1 — ảnh mẫu của đề bài | Hình 2 — Barack Obama (khoảng 51 tuổi trong ảnh) |
| --- | --- |
| ![Ảnh mẫu của đề bài](docs/screenshots/hinh1-anh-mau.png) | ![Obama](docs/screenshots/hinh2-obama.png) |
| Nữ · 99,9% · ≈ 37 tuổi · khung 897×907 px · 0,9 giây | Nam · 100,0% · ≈ 49 tuổi · khung 820×577 px · 0,9 giây (lệch 2 tuổi) |

Hai ảnh được chụp từ bản đang chạy tại https://facelens.streamlit.app/ (Hình 1 ngày 26/12/2026, Hình 2 ngày 24/12/2026; chỉ ẩn thanh công cụ và huy hiệu của nền tảng Streamlit, không sửa nội dung kết quả).

## Cách hoạt động

```text
Ảnh (≤ 12 MB, JPG/PNG/WEBP)
  │  trình duyệt: xoay theo EXIF, thu nhỏ ≤ 1600 px, xuất JPEG
  ▼
app/inference.py  (chạy trong tiến trình Streamlit hoặc sau FastAPI)
  │  1. Kiểm tra ảnh, giới hạn 60 MP     → Pillow
  │  2. Phát hiện khuôn mặt               → YuNet (OpenCV), ngưỡng 0.6, NMS 0.3
  │  3. Đệm 10% mỗi cạnh, resize 224×224, chuẩn hóa ImageNet
  │  4. FaceAge ClientScan (ONNX, CPU)    → tuổi (CORAL) + giới tính (softmax)
  │  5. Vẽ khung + nhãn tiếng Việt         → Pillow
  ▼
Kết quả: faces[], annotated_image, timing_ms, model metadata
```

- **Bản công khai (Streamlit):** `streamlit_app.py` dựng component từ `index.html` + `assets/` + `samples/`, gọi `app/inference.py` trực tiếp trong cùng tiến trình Python.
- **Bản FastAPI (tuỳ chọn, chạy local/tự host):** `app/main.py` phục vụ cùng giao diện và JSON API (`/api/health`, `/api/analyze`).

### Vì sao chọn FaceAge ClientScan?

| Tiêu chí | FaceAge ClientScan |
| --- | --- |
| Kiến trúc | DINOv3-ViT-L/16 + CORAL ordinal regression + softmax 2 lớp |
| Dung lượng ONNX fp32 | ~1,22 GB (tải lúc khởi động, cache trong container) |
| Tuổi | Hồi quy thứ bậc 100 ngưỡng, đầu ra liên tục 0–100 |
| Giới tính | Phân loại nhị phân kèm xác suất |
| Benchmark tác giả công bố | LAGENDA 84k: MAE 3,555 · CS@5 75,5% · gender 97,75%; trung bình 8 bộ dữ liệu MAE 4,884 |
| Phù hợp bài lab | Có sẵn trọng số mở, miễn phí, chạy CPU, không cần huấn luyện |

> Các con số trên do tác giả mô hình tự công bố trên bộ dữ liệu của họ; đây là kết quả tham khảo, **không phải cam kết** cho mọi bức ảnh hay mọi nhóm người (đặc biệt với khuôn mặt Việt Nam/Đông Nam Á). App không tự nhận là “chính xác tuyệt đối”.

Chi tiết kỹ thuật đáng chú ý:

- **Đệm 10% mỗi cạnh** đúng theo `infer_onnx.py` của tác giả (model card ghi rõ nếu bỏ đệm, MAE tăng lên ~3,758). Bản Gradio chính thức dùng 0,2 và có fallback toàn ảnh; FaceLens chủ động không làm theo hai điểm này.
- **Không fallback toàn ảnh.** Ảnh không có khuôn mặt trả về `face_count: 0` và thông báo tiếng Việt rõ ràng.
- **CORAL:** `age = Σ σ(logit_k)` với 100 ngưỡng; thanh trượt không phải xác suất tuổi nên app không hiển thị phần trăm cho tuổi.
- **Giới tính:** softmax 2 lớp (0 = Nữ, 1 = Nam) — là dự đoán nhị phân từ đặc điểm khuôn mặt, **không phản ánh bản dạng giới**.
- **Bộ nhớ phẳng trên container nhỏ:** ONNX Runtime chạy tuần tự, tắt CPU memory arena và memory pattern, mặc định 2 luồng CPU, giải phóng page cache của tệp model sau khi nạp. RAM ổn định ~1,4–1,5 GB thay vì tăng dần, phù hợp giới hạn 2,7 GB của Streamlit Community Cloud; **không đổi model, không đổi tiền xử lý, không đổi kết quả**.

## Công nghệ

| Lớp | Công cụ |
| --- | --- |
| Giao diện | HTML5, CSS3, JavaScript ES2020 thuần (không framework, không bước build) |
| Bản công khai | Streamlit 1.69 (custom component toàn trang) trên Streamlit Community Cloud |
| Backend tuỳ chọn | Python 3.12+, FastAPI, Uvicorn (`app/main.py`) |
| Suy luận | ONNX Runtime 1.32 (CPUExecutionProvider, fp32) |
| Thị giác | OpenCV (`FaceDetectorYN` / YuNet 2023mar), Pillow |
| Mô hình | [TrungTran/faceage_ClientScan](https://huggingface.co/TrungTran/faceage_ClientScan) |
| Trang giới thiệu | Hugging Face Static Space `Arsaic/facelens` |
| Kiểm thử | pytest (unit + integration tuỳ chọn), Playwright Core (E2E trình duyệt) |

## Chạy local

Yêu cầu: Python 3.11+ (đã kiểm thử với 3.14), kết nối Internet cho lần tải mô hình đầu tiên.

```bash
git clone https://github.com/ArsaicGH/facelens-age-gender.git
cd facelens-age-gender

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

Model nằm trong repo có gate trên Hugging Face. Cần đăng nhập và chấp nhận điều khoản truy cập của model trước:

```bash
hf auth login          # token chỉ cần quyền đọc model
hf download TrungTran/faceage_ClientScan faceage_dino_fp32.onnx --local-dir models
```

Cách 1 — chạy bản công khai (Streamlit) tại http://127.0.0.1:8501:

```bash
# PowerShell
$env:FACEAGE_MODEL_PATH = "models\faceage_dino_fp32.onnx"
streamlit run streamlit_app.py
```

Cách 2 — chạy bản FastAPI tại http://127.0.0.1:8000:

```bash
# PowerShell
$env:FACEAGE_MODEL_PATH = "models\faceage_dino_fp32.onnx"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Nếu không đặt `FACEAGE_MODEL_PATH`, app sẽ tải model từ Hugging Face Hub vào cache (dùng `HF_TOKEN` nếu chưa `hf auth login`). Lần khởi động đầu tiên có thể mất vài chục giây đến vài phút tuỳ mạng; các lần sau lấy từ cache.

### Biến môi trường

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `HF_TOKEN` | — | Token đọc model gated (bắt buộc khi chưa đăng nhập bằng `hf auth login`; trên Streamlit Cloud đặt trong **Secrets**) |
| `FACEAGE_MODEL_REPO` | `TrungTran/faceage_ClientScan` | Repo chứa mô hình |
| `FACEAGE_MODEL_FILE` | `faceage_dino_fp32.onnx` | Tên tệp ONNX |
| `FACEAGE_MODEL_PATH` | — | Đường dẫn ONNX cục bộ (ưu tiên hơn tải mạng) |
| `FACEAGE_MODEL_LOAD_SECONDS` | `0` | Độ trễ giả lập khi nạp model (chỉ dùng để kiểm thử trạng thái đang tải) |
| `FACELENS_MAX_UPLOAD_BYTES` | `16777216` | Giới hạn upload phía máy chủ (16 MB, áp dụng cho FastAPI) |
| `FACELENS_MAX_IMAGE_SIDE` | `1600` | Cạnh dài tối đa khi suy luận |
| `FACELENS_MAX_FACES` | `6` | Số khuôn mặt tối đa mỗi ảnh |
| `FACELENS_MIN_FACE_PX` | `24` | Kích thước khuôn mặt tối thiểu (px) |
| `FACELENS_CROP_PAD` | `0.10` | Tỉ lệ đệm quanh khuôn mặt (không nên đổi) |
| `FACELENS_DETECT_THRESHOLD` | `0.6` | Ngưỡng điểm phát hiện khuôn mặt |
| `FACELENS_LOAD_TIMEOUT` | `240` | Thời gian chờ tối đa cho request khi mô hình đang nạp (giây) |
| `ORT_NUM_THREADS` | `2` | Số luồng ONNX Runtime (giữ RAM thấp trên container nhỏ) |
| `FACELENS_LOG_LEVEL` | `INFO` | Mức log |

## API (bản FastAPI)

Cùng origin với giao diện; mọi phản hồi lỗi có dạng `{"error": {"code": "...", "message": "..."}}`.

### `GET /api/health`

```json
{
  "status": "ready",
  "stage": "Sẵn sàng",
  "model": "FaceAge ClientScan",
  "backbone": "DINOv3-ViT-L/16",
  "detector": "YuNet",
  "max_faces": 6,
  "version": "1.0.0",
  "load_seconds": 5.4
}
```

`status` ∈ `loading | ready | error`. Khi `error`, có thêm `error.code` và `error.message`.

### `POST /api/analyze`

`multipart/form-data` với trường `file`. Ví dụ:

```bash
curl -s -F "file=@samples/sample-group.jpg" http://127.0.0.1:8000/api/analyze
```

```json
{
  "faces": [
    {
      "id": 1,
      "bbox": [280, 81, 554, 496],
      "detection_confidence": 0.8772,
      "age": 25.2,
      "gender": "male",
      "gender_label": "Nam",
      "gender_confidence": 0.9859,
      "gender_uncertain": false
    }
  ],
  "face_count": 1,
  "image": { "width": 1600, "height": 1067 },
  "annotated_image": "data:image/jpeg;base64,...",
  "timing_ms": { "detect": 48.0, "predict": 1742.1, "total": 1884.5, "request": 1901.2 },
  "model": {
    "name": "FaceAge ClientScan",
    "backbone": "DINOv3-ViT-L/16",
    "detector": "YuNet",
    "age_head": "CORAL ordinal regression (100 thresholds)",
    "gender_head": "Softmax classification (2 classes)",
    "crop_pad": 0.1
  }
}
```

Mã lỗi thường gặp: `invalid_image` (400), `empty_file` (400), `file_too_large` (413), `model_unavailable` / `model_access_denied` / `model_download_failed` / `model_timeout` / `model_load_failed` / `detector_missing` (503), `inference_failed` (500).

## Kiểm thử

```bash
pip install -r requirements-dev.txt

# Unit test nhanh, không cần tải mô hình
pytest -q

# Bao gồm integration test với mô hình thật (cần model đã cache hoặc FACEAGE_MODEL_PATH)
# PowerShell: $env:FACELENS_RUN_MODEL_TESTS = "1"
FACELENS_RUN_MODEL_TESTS=1 pytest -q      # 29 passed
```

E2E trình duyệt cho bản FastAPI (tuỳ chọn, dùng Edge/Chrome cài sẵn qua Playwright Core):

```bash
npm install
npm run test:e2e                       # kiểm tra http://127.0.0.1:8000
```

Bản Streamlit đã được kiểm thử thêm bằng Playwright: tải tệp, ảnh mẫu của đề, ảnh có sẵn trong app, ảnh nhóm, ảnh không có mặt, xử lý lỗi, bố cục mobile, hộp thoại webcam (camera giả lập) và kiểm tra trực tiếp trên bản live.

## Triển khai

### 1. Ứng dụng chính — Streamlit Community Cloud

- Repository: `ArsaicGH/facelens-age-gender`, nhánh `main`.
- Main file: `streamlit_app.py` (Streamlit tự cài `requirements.txt`, `packages.txt` và đọc `.streamlit/config.toml`).
- Secrets: `HF_TOKEN` = token **chỉ có quyền đọc** của tài khoản Hugging Face đã chấp nhận điều khoản model `TrungTran/faceage_ClientScan`. Không bao giờ commit token vào repo.
- Kết quả: một link công khai https://facelens.streamlit.app/ — mở là dùng, không cài đặt gì.

Ghi chú vận hành:

- Container Streamlit Community Cloud giới hạn ~2,7 GB RAM và 1 CPU. Model fp32 nặng ~1,22 GB nên `app/inference.py` được cấu hình để RAM phẳng (~1,4–1,5 GB): tắt CPU memory arena, tắt memory pattern, chạy tuần tự, mặc định 2 luồng và giải phóng page cache của tệp model sau khi nạp. Kết quả suy luận không đổi.
- App có thể ngủ sau thời gian không truy cập; lần mở đầu tiên sẽ đánh thức app và nạp model (khoảng 10–15 giây), giao diện hiển thị trạng thái chờ rồi tự phân tích.
- Ảnh không được lưu xuống đĩa; mỗi lượt suy luận chỉ giữ ảnh trong bộ nhớ của phiên.

### 2. Trang giới thiệu — Hugging Face Static Space

- `space/` chứa `index.html` (tự chứa, font và CSS nhúng sẵn), `README.md` có YAML front matter `sdk: static`, `preview-1.jpg`, `preview-2.jpg`.
- Space: https://huggingface.co/spaces/Arsaic/facelens — là **trang giới thiệu tĩnh** và nút dẫn thẳng sang ứng dụng đầy đủ ở Streamlit; Space không tự chạy suy luận vì tài khoản mới chưa đủ điều kiện chạy app Docker trực tiếp trên Spaces.
- Cập nhật trang: sửa trong `space/` rồi tải lên Space `Arsaic/facelens` (repo_type=`space`).

### 3. Bản FastAPI tự host (tuỳ chọn)

- `uvicorn app.main:app --host 0.0.0.0 --port 7860` sau reverse proxy, hoặc dùng `Dockerfile` có sẵn (`docker build -t facelens . && docker run -p 7860:7860 -e HF_TOKEN=... facelens`).
- Nếu chạy trên máy RAM hạn chế, giữ `ORT_NUM_THREADS=2` và `FACELENS_MAX_IMAGE_SIDE` hợp lý.

## Cấu trúc dự án

```text
facelens/
├── streamlit_app.py          # bản công khai trên Streamlit Community Cloud (UI toàn trang + suy luận)
├── app/
│   ├── __init__.py
│   ├── inference.py          # YuNet + ONNX + CORAL/softmax + vẽ nhãn + cấu hình RAM thấp
│   └── main.py               # FastAPI API (tuỳ chọn, chạy local/tự host)
├── assets/
│   ├── css/styles.css        # giao diện “editorial laboratory”
│   ├── js/app.js             # luồng tải ảnh, webcam, trạng thái, kết quả
│   ├── fonts/                # Be Vietnam Pro, Lora, JetBrains Mono (OFL)
│   └── img/favicon.svg
├── models/
│   └── face_detection_yunet_2023mar.onnx
├── samples/                  # 3 ảnh mẫu (Unsplash License)
├── scripts/smoke_infer.py    # chạy nhanh inference trên tệp ảnh
├── space/                    # HF Static Space giới thiệu FaceLens (index.html + preview + README)
├── docs/screenshots/         # ảnh chụp thật từ app đang chạy
├── tests/                    # unit, integration, e2e
├── .streamlit/config.toml    # theme Streamlit + ẩn chi tiết lỗi
├── .dockerignore / Dockerfile
├── requirements.txt / requirements-dev.txt / packages.txt
├── LICENSE
└── NOTICE
```

## Giới hạn & sử dụng có trách nhiệm

- **Tuổi** là ước lượng từ ngoại hình. Sai số tăng khi ảnh mờ, thiếu sáng, ngược sáng, khuôn mặt nghiêng, bị che (khẩu trang, kính râm, tóc), ảnh chụp xa, ảnh đã qua chỉnh sửa/filter, hoặc trẻ em/người rất lớn tuổi.
- **Giới tính** là dự đoán nhị phân của mô hình, không phải bản dạng giới. Độ tin cậy thấp (< 65%) được cảnh báo rõ.
- Mô hình được huấn luyện chủ yếu trên dữ liệu khuôn mặt nước ngoài (LAGENDA và bộ sưu tập riêng của tác giả); hiệu năng trên khuôn mặt Việt Nam chưa được đo lường chính thức trong bài lab này.
- Không dùng FaceLens để xác minh tuổi, kiểm soát ra vào, tuyển dụng, chấm điểm con người hay bất kỳ quyết định nào ảnh hưởng đến một người.
- Không tải lên ảnh của người khác khi chưa được phép. Chỉ dùng ảnh mẫu, ảnh của chính bạn hoặc ảnh người nổi tiếng có tuổi công khai.
- Đây là dự án học tập phi thương mại; không có bảo đảm nào về độ chính xác hay tính sẵn sàng.

## Giấy phép & ghi công

- Mã nguồn FaceLens: [MIT](LICENSE).
- Mô hình [FaceAge ClientScan](https://huggingface.co/TrungTran/faceage_ClientScan) của Trung Thanh Tran: Apache-2.0; backbone DINOv3 của Meta AI tuân theo DINOv3 License. Trọng số mô hình không được phân phối lại trong repo này mà được tải từ Hugging Face Hub khi chạy.
- Bộ phát hiện khuôn mặt YuNet: OpenCV Model Zoo (MIT).
- Font: Be Vietnam Pro, Lora, JetBrains Mono — SIL Open Font License 1.1.
- Ảnh mẫu: [Joseph Gonzalez](https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d), [Brooke Cagle](https://unsplash.com/@brookecagle) và Igor Son trên Unsplash (Unsplash License).
- Xem thêm [NOTICE](NOTICE) để biết đầy đủ nguồn và điều khoản.

Được xây dựng cho **Lab 01 – AI System Design**, lớp 10E1, học sinh Nguyễn Hoàng (2026).
