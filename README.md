# FaceLens — đoán tuổi & giới tính từ khuôn mặt

> **Lab 01 · AI System Design** — Nguyễn Hoàng, lớp 10E1  
> Ứng dụng web miễn phí, minh bạch và có trách nhiệm: tải ảnh lên, xem từng khuôn mặt được phát hiện cùng **ước lượng tuổi** và **dự đoán giới tính**.

**Demo trực tiếp:** https://arsaic-facelens.hf.space  
**Hugging Face Space:** https://huggingface.co/spaces/Arsaic/facelens  
**Mã nguồn:** https://github.com/ArsaicGH/facelens-age-gender

![Giao diện FaceLens](docs/screenshots/hero.png)

## Điểm nổi bật

- **Phát hiện khuôn mặt trước, dự đoán sau.** YuNet tìm từng khuôn mặt; nếu ảnh không có khuôn mặt, app dừng và báo rõ, **không đoán bừa trên toàn ảnh**.
- **Mô hình mạnh, không huấn luyện lại.** Dùng sẵn [FaceAge ClientScan](https://huggingface.co/TrungTran/faceage_ClientScan) — DINOv3-ViT-L/16 (~307M tham số) với đầu CORAL cho tuổi và softmax 2 lớp cho giới tính — chạy ONNX Runtime trên CPU.
- **Nhiều khuôn mặt trong một ảnh.** Vẽ khung, đánh số, ghi nhãn tiếng Việt cho tối đa 6 khuôn mặt và trả về kết quả riêng cho từng khuôn mặt.
- **Nhiều cách đưa ảnh vào.** Kéo thả, chọn tệp, dán `Ctrl+V`, chụp webcam hoặc bấm ảnh mẫu. Ảnh được thu nhỏ an toàn phía trình duyệt (tối đa 1600 px, JPEG) trước khi gửi.
- **Trung thực khi trình bày.** Tuổi là ước lượng (không gắn “% tin cậy” giả tạo). Phần trăm tin cậy chỉ dùng cho giới tính và phát hiện khuôn mặt; nếu xác suất giới tính < 65%, app ghi rõ **“chưa chắc chắn”**.
- **Riêng tư.** Ảnh chỉ xử lý trong bộ nhớ của phiên, không ghi xuống đĩa, không lưu log nội dung ảnh, không gửi bên thứ ba. Không có tài khoản, không quảng cáo, không theo dõi.
- **Giao diện tự chủ.** HTML/CSS/JS thuần, font Lora + Be Vietnam Pro + JetBrains Mono tự host, không gọi CDN; hỗ trợ bàn phím, trình đọc màn hình và `prefers-reduced-motion`.

## Ảnh chụp màn hình

| Ảnh mẫu | Ảnh người dùng chọn |
| --- | --- |
| _(cập nhật từ app đang chạy)_ | _(cập nhật từ app đang chạy)_ |

## Cách hoạt động

```text
Ảnh (≤ 12 MB, JPG/PNG/WEBP)
  │  trình duyệt: xoay theo EXIF, thu nhỏ ≤ 1600 px, xuất JPEG
  ▼
POST /api/analyze  (FastAPI)
  │  1. Kiểm tra ảnh, giới hạn 60 MP     → Pillow
  │  2. Phát hiện khuôn mặt               → YuNet (OpenCV), ngưỡng 0.6, NMS 0.3
  │  3. Đệm 10% mỗi cạnh, resize 224×224, chuẩn hóa ImageNet
  │  4. FaceAge ClientScan (ONNX, CPU)    → tuổi (CORAL) + giới tính (softmax)
  │  5. Vẽ khung + nhãn tiếng Việt         → Pillow
  ▼
JSON: faces[], annotated_image (data URL), timing_ms, model
```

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

## Công nghệ

| Lớp | Công cụ |
| --- | --- |
| Giao diện | HTML5, CSS3, JavaScript ES2020 thuần (không framework, không bước build) |
| Backend | Python 3.12+, FastAPI, Uvicorn |
| Suy luận | ONNX Runtime (CPUExecutionProvider) |
| Thị giác | OpenCV (`FaceDetectorYN` / YuNet 2023mar), Pillow |
| Mô hình | [TrungTran/faceage_ClientScan](https://huggingface.co/TrungTran/faceage_ClientScan) |
| Triển khai | Docker trên Hugging Face Spaces (CPU Basic, miễn phí) |
| Kiểm thử | pytest (unit + integration tuỳ chọn), Playwright Core (E2E tuỳ chọn) |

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
# Lệnh hf có sẵn sau khi cài requirements.txt
hf auth login
# sau đó chạy server
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000. Lần khởi động đầu tiên sẽ tải ~1,22 GB vào cache Hugging Face (vài chục giây đến vài phút tuỳ mạng). Các lần sau lấy từ cache.

Nếu đã có sẵn tệp ONNX, có thể trỏ trực tiếp để bỏ qua bước tải:

```bash
# PowerShell
$env:FACEAGE_MODEL_PATH = "D:\models\faceage_dino_fp32.onnx"
uvicorn app.main:app --port 8000
```

### Biến môi trường

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `HF_TOKEN` | — | Token đọc model gated (bắt buộc khi chưa đăng nhập bằng `hf auth login`; trên Space đặt làm Secret) |
| `FACEAGE_MODEL_REPO` | `TrungTran/faceage_ClientScan` | Repo chứa mô hình |
| `FACEAGE_MODEL_FILE` | `faceage_dino_fp32.onnx` | Tên tệp ONNX |
| `FACEAGE_MODEL_PATH` | — | Đường dẫn ONNX cục bộ (ưu tiên hơn tải mạng) |
| `FACELENS_EAGER_LOAD` | `1` | Tải mô hình ngay khi server khởi động |
| `FACELENS_MAX_UPLOAD_BYTES` | `16777216` | Giới hạn upload phía máy chủ (16 MB) |
| `FACELENS_MAX_IMAGE_SIDE` | `1600` | Cạnh dài tối đa khi suy luận |
| `FACELENS_MAX_FACES` | `6` | Số khuôn mặt tối đa mỗi ảnh |
| `FACELENS_CROP_PAD` | `0.10` | Tỉ lệ đệm quanh khuôn mặt (không nên đổi) |
| `FACELENS_DETECT_THRESHOLD` | `0.6` | Ngưỡng điểm phát hiện khuôn mặt |
| `FACELENS_LOAD_TIMEOUT` | `240` | Thời gian chờ tối đa cho request khi mô hình đang nạp (giây) |
| `ORT_NUM_THREADS` | `0` (tự động) | Số luồng ONNX Runtime |
| `FACELENS_LOG_LEVEL` | `INFO` | Mức log |

## API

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

Các header an toàn được bật sẵn: CSP nghiêm ngặt (không inline script/style, chỉ self + data/blob cho ảnh; `frame-ancestors` chỉ cho phép chính app và Hugging Face để Space nhúng được iframe), `X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy` (chỉ camera cho webcam), `Cross-Origin-Opener-Policy`, cache `no-store` cho API. Không đặt `X-Frame-Options` vì header này sẽ chặn trang Hugging Face Space nhúng app.

## Kiểm thử

```bash
pip install -r requirements-dev.txt

# Unit test nhanh, không cần tải mô hình
pytest -q

# Bao gồm integration test với mô hình thật (cần model đã cache hoặc FACEAGE_MODEL_PATH)
# PowerShell: $env:FACELENS_RUN_MODEL_TESTS = "1"
FACELENS_RUN_MODEL_TESTS=1 pytest -q
```

E2E trình duyệt (tuỳ chọn, dùng Edge/Chrome cài sẵn qua Playwright Core):

```bash
npm install
npm run test:e2e                       # kiểm tra http://127.0.0.1:8000
BASE_URL=https://arsaic-facelens.hf.space npm run test:e2e
```

## Triển khai lên Hugging Face Spaces

1. Tạo Docker Space công khai (ví dụ `Arsaic/facelens`), chọn phần cứng **CPU Basic** miễn phí.
2. Thêm Secret `HF_TOKEN` trong **Settings → Variables and secrets** (token chỉ cần quyền đọc; tài khoản phải được cấp quyền truy cập model `TrungTran/faceage_ClientScan`). Không commit token vào repo.
3. Đưa mã nguồn lên Space: `Dockerfile`, `requirements.txt`, `index.html`, `app/`, `assets/`, `samples/`, `models/` và `README.md` có YAML front matter `sdk: docker`, `app_port: 7860` (xem [`space/README.md`](space/README.md)).
4. Space build image, chạy Uvicorn ở cổng `7860`; container tải mô hình từ Hugging Face Hub vào `/home/user/.cache/huggingface`. Healthcheck gọi `/api/health`.

Ghi chú vận hành:

- Container dùng user không phải root (`uid 1000`), có `libgomp1` cho ONNX Runtime và `libglib2.0-0` cho OpenCV headless.
- Space miễn phí có thể ngủ sau thời gian không truy cập; lần mở đầu tiên sẽ đánh thức container và có thể mất 1–2 phút để tải mô hình. Giao diện hiển thị trạng thái “Đang khởi động” và tự phân tích khi mô hình sẵn sàng.
- Nếu đổi sang phần cứng yếu hơn, có thể giảm `FACELENS_MAX_IMAGE_SIDE` hoặc đặt `ORT_NUM_THREADS`.

## Cấu trúc dự án

```text
facelens/
├── app/
│   ├── __init__.py
│   ├── inference.py          # YuNet + ONNX + CORAL/softmax + vẽ nhãn
│   └── main.py               # FastAPI, API, header bảo mật, static
├── assets/
│   ├── css/styles.css        # giao diện “editorial laboratory”
│   ├── js/app.js             # luồng tải ảnh, webcam, trạng thái, kết quả
│   ├── fonts/                # Be Vietnam Pro, Lora, JetBrains Mono (OFL)
│   └── img/favicon.svg
├── models/
│   └── face_detection_yunet_2023mar.onnx
├── samples/                  # 3 ảnh mẫu (Unsplash License)
├── scripts/smoke_infer.py    # chạy nhanh inference trên tệp ảnh
├── space/README.md           # README cho Hugging Face Space (có front matter)
├── docs/screenshots/         # ảnh chụp thật từ app đang chạy
├── tests/                    # unit, integration, e2e
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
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
