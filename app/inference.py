"""Inference engine for FaceLens.

Pipeline
--------
1. YuNet (OpenCV) detects faces in the uploaded image.
2. Every face crop is padded by 10 % (each side), resized to 224x224 and
   ImageNet-normalised.
3. FaceAge ClientScan (DINOv3-ViT-L/16 -> CORAL age head + 2-class gender
   head, exported to ONNX) predicts age and gender on CPU.

The model weights are downloaded once from the Hugging Face Hub and cached by
``huggingface_hub``. Images are processed in memory only and never persisted.
"""

from __future__ import annotations

import base64
import io
import logging
import math
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

logger = logging.getLogger("facelens.inference")

# ---------------------------------------------------------------------------
# Paths & configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
YUNET_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
FONT_SEMIBOLD_PATH = BASE_DIR / "assets" / "fonts" / "BeVietnamPro-SemiBold.ttf"

MODEL_REPO = os.getenv("FACEAGE_MODEL_REPO", "TrungTran/faceage_ClientScan")
MODEL_FILE = os.getenv("FACEAGE_MODEL_FILE", "faceage_dino_fp32.onnx")
LOCAL_MODEL_PATH = os.getenv("FACEAGE_MODEL_PATH", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None

MAX_IMAGE_SIDE = int(os.getenv("FACELENS_MAX_IMAGE_SIDE", "1600"))
MAX_FACES = int(os.getenv("FACELENS_MAX_FACES", "6"))
MIN_FACE_PX = int(os.getenv("FACELENS_MIN_FACE_PX", "24"))
CROP_PAD = float(os.getenv("FACELENS_CROP_PAD", "0.10"))
DETECT_SCORE_THRESHOLD = float(os.getenv("FACELENS_DETECT_THRESHOLD", "0.6"))
UNSAFE_GENDER_CONFIDENCE = 0.65
LOAD_TIMEOUT_SECONDS = float(os.getenv("FACELENS_LOAD_TIMEOUT", "240"))
MODEL_LOAD_SECONDS = float(os.getenv("FACELENS_MODEL_LOAD_SECONDS", "0"))

# Pre-processing constants — must match the official FaceAge inference code.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_IMG_SIZE = 224

GENDER_LABELS = {"female": "Nữ", "male": "Nam"}

# Warm, high-contrast palette that stays legible on photographs.
_PALETTE = (
    (255, 128, 92),   # coral
    (111, 214, 190),  # mint
    (247, 198, 82),   # gold
    (126, 190, 247),  # sky
    (205, 164, 240),  # lilac
    (164, 214, 122),  # leaf
)
_INK = (15, 27, 23)
_JPEG_QUALITY = 88


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class FaceLensError(Exception):
    """Base error with a stable code and a safe, user-facing message."""

    code = "facelens_error"
    status_code = 400

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code


class InvalidImageError(FaceLensError):
    code = "invalid_image"
    status_code = 400


class FileTooLargeError(FaceLensError):
    code = "file_too_large"
    status_code = 413


class ModelUnavailableError(FaceLensError):
    code = "model_unavailable"
    status_code = 503


# ---------------------------------------------------------------------------
# Model state
# ---------------------------------------------------------------------------

@dataclass
class _EngineState:
    status: str = "idle"  # idle | loading | ready | error
    stage: str = "Chưa khởi động"
    error_code: str | None = None
    error_message: str | None = None
    session: Any = None
    input_name: str | None = None
    input_fp16: bool = False
    age_output_index: int = 0
    gender_output_index: int = 1
    detector: Any = None
    load_seconds: float | None = None
    finished: threading.Event = field(default_factory=threading.Event)
    load_lock: threading.Lock = field(default_factory=threading.Lock)
    infer_lock: threading.Lock = field(default_factory=threading.Lock)


_state = _EngineState()
_loader_thread: threading.Thread | None = None


def _redact(text: str) -> str:
    """Remove anything that looks like a Hugging Face token from logs."""
    if HF_TOKEN:
        text = text.replace(HF_TOKEN, "***")
    text = re.sub(r"hf_[A-Za-z0-9]{8,}", "hf_***", text)
    return text


def _model_load_policy() -> tuple[str, str]:
    """Return (error_code, user-facing message) from the last load failure."""
    code = _state.error_code or "model_load_failed"
    messages = {
        "model_access_denied": (
            "Chưa thể tải mô hình FaceAge ClientScan. Hãy kiểm tra điều khoản truy cập "
            "model và token Hugging Face của máy chủ."
        ),
        "model_download_failed": (
            "Không tải được mô hình FaceAge ClientScan từ Hugging Face. Vui lòng thử lại sau."
        ),
        "model_timeout": (
            "Mô hình AI mất quá nhiều thời gian để khởi động. Vui lòng thử lại sau ít phút."
        ),
        "detector_missing": "Máy chủ thiếu tệp bộ phát hiện khuôn mặt YuNet.",
        "model_load_failed": "Không thể khởi động mô hình AI. Vui lòng thử lại sau.",
    }
    return code, messages.get(code, messages["model_load_failed"])


def start_loading(*, force: bool = False) -> None:
    """Start loading the detector + ONNX model in a background thread."""
    global _loader_thread
    with _state.load_lock:
        if _state.status == "ready":
            return
        if _loader_thread is not None and _loader_thread.is_alive():
            return
        if _state.status == "error" and not force:
            return
        _state.status = "loading"
        _state.stage = "Đang tải bộ phát hiện khuôn mặt…"
        _state.error_code = None
        _state.error_message = None
        _state.session = None
        _state.detector = None
        _state.finished.clear()
        _loader_thread = threading.Thread(
            target=_load_worker, name="facelens-model-loader", daemon=True
        )
        _loader_thread.start()


def _resolve_local_model_path() -> Path | None:
    """Resolve FACEAGE_MODEL_PATH against the CWD first, then the project root."""
    if not LOCAL_MODEL_PATH:
        return None
    candidate = Path(LOCAL_MODEL_PATH).expanduser()
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        project_relative = BASE_DIR / candidate
        if project_relative.is_file():
            return project_relative
    return None


def _prepare_hf_cache() -> None:
    """Point huggingface_hub at a writable cache directory.

    Managed platforms (Leapcell, some PaaS sandboxes) make everything except
    /tmp read-only. If no explicit HF_HOME/HF_HUB_CACHE is configured and the
    home cache is not writable, fall back to the system temporary directory.
    """
    if os.getenv("HF_HOME") or os.getenv("HF_HUB_CACHE"):
        return
    home_cache = Path.home() / ".cache"
    try:
        home_cache.mkdir(parents=True, exist_ok=True)
        probe = home_cache / ".facelens-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "facelens-hf"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        os.environ["HF_HOME"] = str(fallback)


def _drop_file_cache(path: str | None) -> None:
    """Release the OS page cache for the model file after loading (Linux).

    The weights already live in the ONNX Runtime heap; keeping a second 1.2 GB
    copy cached in the kernel adds nothing and counts against small container
    memory budgets (e.g. Streamlit Community Cloud).
    """
    if not path or not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _load_worker() -> None:
    started = time.perf_counter()
    try:
        if not YUNET_PATH.is_file():
            _state.error_code = "detector_missing"
            raise FileNotFoundError(f"Missing YuNet model: {YUNET_PATH}")

        import cv2
        import onnxruntime as ort

        detector = cv2.FaceDetectorYN.create(
            model=str(YUNET_PATH),
            config="",
            input_size=(320, 320),
            score_threshold=DETECT_SCORE_THRESHOLD,
            nms_threshold=0.3,
            top_k=100,
        )
        if detector is None:
            _state.error_code = "model_load_failed"
            raise RuntimeError("OpenCV could not create the YuNet detector")

        _state.stage = "Đang tải mô hình FaceAge ClientScan…"

        onnx_path: str | None = None
        local_model = _resolve_local_model_path()
        if local_model is not None:
            onnx_path = str(local_model)
        else:
            try:
                from huggingface_hub import hf_hub_download

                _prepare_hf_cache()
                onnx_path = hf_hub_download(
                    repo_id=MODEL_REPO,
                    filename=MODEL_FILE,
                    token=HF_TOKEN,
                )
            except Exception as exc:  # access / network / disk
                text = _redact(f"{type(exc).__name__}: {exc}")
                name = type(exc).__name__.lower()
                if (
                    "gated" in name
                    or "401" in text
                    or "403" in text
                    or "unauthorized" in text
                    or "access" in name
                ):
                    _state.error_code = "model_access_denied"
                else:
                    _state.error_code = "model_download_failed"
                logger.error("Model download failed: %s", text[:900])
                return

        _state.stage = "Đang nạp mô hình vào bộ nhớ…"

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        threads = int(os.getenv("ORT_NUM_THREADS", "2"))
        if threads > 0:
            options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Managed hosts (Streamlit Community Cloud: 2.7 GB RAM) run the model
        # next to the web server. The CPU memory arena and memory pattern keep
        # large transient buffers alive after every request, which adds up to
        # hundreds of MB; releasing them keeps the footprint flat.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False

        session = ort.InferenceSession(
            onnx_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        model_input = session.get_inputs()[0]
        input_name = model_input.name
        input_fp16 = "float16" in str(model_input.type)

        outputs = session.get_outputs()
        age_idx, gender_idx = 0, 1
        for idx, output in enumerate(outputs):
            shape = list(output.shape or [])
            last = shape[-1] if shape else None
            if last == 100:
                age_idx = idx
            elif last == 2:
                gender_idx = idx

        # Warm-up run: allocates memory and makes the first real request fast.
        warm = np.zeros((1, 3, _IMG_SIZE, _IMG_SIZE), dtype=np.float32)
        if input_fp16:
            warm = warm.astype(np.float16)
        session.run(None, {input_name: warm})
        _drop_file_cache(onnx_path)

        _state.detector = detector
        _state.session = session
        _state.input_name = input_name
        _state.input_fp16 = input_fp16
        _state.age_output_index = age_idx
        _state.gender_output_index = gender_idx
        _state.load_seconds = round(time.perf_counter() - started, 2)
        _state.status = "ready"
        _state.stage = "Sẵn sàng"
        logger.info(
            "FaceAge model ready in %.1fs (CPU, %s, %d inputs, outputs=%s)",
            _state.load_seconds,
            "fp16" if input_fp16 else "fp32",
            len(outputs),
            [o.name for o in outputs],
        )
    except FileNotFoundError as exc:
        _state.error_code = _state.error_code or "detector_missing"
        logger.error("Model file missing: %s", _redact(str(exc))[:500])
    except Exception as exc:  # noqa: BLE001 - never kill the background loader
        _state.error_code = _state.error_code or "model_load_failed"
        logger.error("Model load failed: %s", _redact(f"{type(exc).__name__}: {exc}")[:900])
    finally:
        if _state.status != "ready":
            _state.status = "error"
            _, _state.error_message = _model_load_policy()
        _state.finished.set()


def _ensure_loaded() -> None:
    if _state.status == "idle":
        start_loading()
    if _state.status != "ready":
        remaining = LOAD_TIMEOUT_SECONDS
        if MODEL_LOAD_SECONDS > 0 and not _state.finished.is_set():
            remaining = max(5.0, LOAD_TIMEOUT_SECONDS - MODEL_LOAD_SECONDS)
        if not _state.finished.wait(timeout=remaining):
            _state.error_code = "model_timeout"
            _state.error_message = _model_load_policy()[1]
            raise ModelUnavailableError(_state.error_message, code="model_timeout")
    if _state.status != "ready" or _state.session is None or _state.detector is None:
        code, message = _model_load_policy()
        raise ModelUnavailableError(message, code=code)


def reset_engine_for_tests() -> None:
    """Reset the in-process engine (only used by the test-suite)."""
    global _loader_thread
    with _state.infer_lock:
        _state.status = "idle"
        _state.stage = "Chưa khởi động"
        _state.error_code = None
        _state.error_message = None
        _state.session = None
        _state.detector = None
        _state.input_name = None
        _state.load_seconds = None
        _state.finished.clear()
        _loader_thread = None


def health_snapshot() -> dict[str, Any]:
    """Public status used by /api/health and the UI banner."""
    status = _state.status
    payload: dict[str, Any] = {
        "status": "loading" if status == "idle" else status,
        "stage": _state.stage if status != "idle" else "Đang chờ khởi động",
        "model": "FaceAge ClientScan",
        "backbone": "DINOv3-ViT-L/16",
        "detector": "YuNet",
        "max_faces": MAX_FACES,
        "version": "1.0.0",
    }
    if status == "ready":
        payload["load_seconds"] = _state.load_seconds
    elif status == "error":
        code, message = _model_load_policy()
        payload["error"] = {"code": code, "message": message}
    return payload


# ---------------------------------------------------------------------------
# FaceAge preprocessing / decoding
# ---------------------------------------------------------------------------

def _preprocess(face_rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> [1, 3, 224, 224] float32, ImageNet-normalised."""
    pil = Image.fromarray(face_rgb).resize((_IMG_SIZE, _IMG_SIZE), Image.Resampling.BICUBIC)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[np.newaxis])


def _decode_age(logits: np.ndarray) -> np.ndarray:
    """CORAL ordinal regression: age = sum(sigmoid(logits)) over 100 thresholds."""
    clipped = np.clip(np.asarray(logits, dtype=np.float64), -88.0, 88.0)
    return (1.0 / (1.0 + np.exp(-clipped))).sum(axis=-1)


def _decode_gender(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Softmax over two classes (0 = female, 1 = male)."""
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(values)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    idx = probs.argmax(axis=-1)
    conf = probs[np.arange(len(idx)), idx]
    return idx, conf


# ---------------------------------------------------------------------------
# Image validation / preparation
# ---------------------------------------------------------------------------

MAX_INPUT_PIXELS = 60_000_000


def _open_image(data: bytes) -> Image.Image:
    if not data:
        raise InvalidImageError("Tệp ảnh trống. Hãy chọn ảnh khác.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            if width < 16 or height < 16:
                raise InvalidImageError("Ảnh quá nhỏ để phân tích. Hãy chọn ảnh lớn hơn.")
            if width * height > MAX_INPUT_PIXELS:
                raise InvalidImageError(
                    "Ảnh có độ phân giải quá lớn. Hãy chọn ảnh dưới 60 megapixel."
                )
            probe.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    except InvalidImageError:
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow raises several decode errors
        raise InvalidImageError(
            "Không đọc được ảnh này. Hãy thử ảnh JPG, PNG hoặc WEBP khác."
        ) from exc

    try:
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise InvalidImageError(
            "Không xử lý được định dạng ảnh này. Hãy thử JPG, PNG hoặc WEBP."
        ) from exc


def _resize_for_inference(image: Image.Image) -> Image.Image:
    width, height = image.size
    longest = max(width, height)
    if longest <= MAX_IMAGE_SIDE:
        return image
    scale = MAX_IMAGE_SIDE / float(longest)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# Detection, prediction & annotation
# ---------------------------------------------------------------------------

def _clamp_box(x: float, y: float, w: float, h: float, width: int, height: int) -> tuple[int, int, int, int, int, int]:
    x0 = max(0, min(width - 1, int(round(x))))
    y0 = max(0, min(height - 1, int(round(y))))
    x1 = max(x0 + 1, min(width, int(round(x + w))))
    y1 = max(y0 + 1, min(height, int(round(y + h))))
    return x0, y0, x1, y1, x1 - x0, y1 - y0


def _detect_faces(image: Image.Image, detector: Any) -> tuple[list[dict[str, Any]], float]:
    """Run YuNet and return padded boxes (sorted by face area, largest first)."""
    import cv2

    started = time.perf_counter()
    rgb = np.asarray(image, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = rgb.shape[:2]

    detector.setInputSize((width, height))
    _, raw_faces = detector.detect(bgr)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    if raw_faces is None or len(raw_faces) == 0:
        return [], elapsed_ms

    candidates: list[dict[str, Any]] = []
    for raw in raw_faces:
        values = np.asarray(raw, dtype=np.float32).ravel()
        if values.size < 5:
            continue
        x, y, fw, fh = (float(v) for v in values[:4])
        score = float(values[14]) if values.size > 14 else float(values[4])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(fw) and math.isfinite(fh)):
            continue
        if fw <= 0 or fh <= 0:
            continue
        x0, y0, x1, y1, bw, bh = _clamp_box(x, y, fw, fh, width, height)

        # 10 % proportional padding on every side, as required by FaceAge.
        px0 = max(0, int(x0 - bw * CROP_PAD))
        py0 = max(0, int(y0 - bh * CROP_PAD))
        px1 = min(width, int(x1 + bw * CROP_PAD))
        py1 = min(height, int(y1 + bh * CROP_PAD))
        if (px1 - px0) < MIN_FACE_PX or (py1 - py0) < MIN_FACE_PX:
            continue

        candidates.append(
            {
                "raw_bbox": (x0, y0, x1, y1),
                "bbox": (px0, py0, px1, py1),
                "area": (x1 - x0) * (y1 - y0),
                "detection_confidence": round(min(1.0, max(0.0, score)), 4),
            }
        )

    candidates.sort(key=lambda item: item["area"], reverse=True)
    return candidates[:MAX_FACES], elapsed_ms


def _predict_faces(
    image: Image.Image, candidates: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], float]:
    """Batch all face crops through the ONNX model."""
    session = _state.session
    input_name = _state.input_name
    if session is None or input_name is None:
        raise ModelUnavailableError("Mô hình AI chưa sẵn sàng. Vui lòng thử lại.")

    started = time.perf_counter()
    rgb = np.asarray(image, dtype=np.uint8)
    batch_items: list[np.ndarray] = []
    for item in candidates:
        x0, y0, x1, y1 = item["bbox"]
        crop = rgb[y0:y1, x0:x1]
        batch_items.append(_preprocess(crop))

    batch = np.concatenate(batch_items, axis=0)
    if _state.input_fp16:
        batch = batch.astype(np.float16)

    outputs = session.run(None, {input_name: batch})
    age_logits = np.asarray(outputs[_state.age_output_index], dtype=np.float64)
    gender_logits = np.asarray(outputs[_state.gender_output_index], dtype=np.float64)

    ages = _decode_age(age_logits.reshape(-1, age_logits.shape[-1]))
    gender_idx, gender_conf = _decode_gender(gender_logits.reshape(-1, gender_logits.shape[-1]))
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    faces: list[dict[str, Any]] = []
    for i, item in enumerate(candidates):
        age = float(max(0.0, min(100.0, ages[i])))
        conf = float(max(0.0, min(1.0, gender_conf[i])))
        gender = "male" if int(gender_idx[i]) == 1 else "female"
        faces.append(
            {
                "id": i + 1,
                "bbox": list(item["bbox"]),
                "detection_confidence": item["detection_confidence"],
                "age": round(age, 1),
                "gender": gender,
                "gender_label": GENDER_LABELS[gender],
                "gender_confidence": round(conf, 4),
                "gender_uncertain": conf < UNSAFE_GENDER_CONFIDENCE,
            }
        )
    return faces, elapsed_ms


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(str(FONT_SEMIBOLD_PATH), size=size)
    except Exception:  # noqa: BLE001 - fall back gracefully if the font is absent
        logger.warning("Be Vietnam Pro font not found at %s", FONT_SEMIBOLD_PATH)
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _fit_label_font(draw: ImageDraw.ImageDraw, label: str, base_size: int, max_width: int):
    size = base_size
    while size > 10:
        font = _font(size)
        box = draw.textbbox((0, 0), label, font=font)
        if (box[2] - box[0]) <= max_width:
            return font, box
        size -= 2
    font = _font(max(10, size))
    return font, draw.textbbox((0, 0), label, font=font)


def _annotate(image: Image.Image, faces: list[dict[str, Any]]) -> Image.Image:
    """Draw boxes and readable Vietnamese labels on a copy of the image."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    short_side = min(width, height)
    base_size = max(15, round(short_side * 0.032))
    line_width = max(3, round(short_side / 280))

    for i, face in enumerate(faces):
        color = _PALETTE[i % len(_PALETTE)]
        x0, y0, x1, y1 = (int(v) for v in face["bbox"])
        # Dark outer stroke keeps the coloured box visible on bright photos.
        draw.rectangle([x0, y0, x1, y1], outline=_INK, width=line_width + 4)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=line_width)

        # Small corner brackets add a viewfinder feel without clutter.
        corner = max(12, line_width * 4)
        bracket = max(2, line_width - 1)
        for (cx, cy, dx, dy) in (
            (x0, y0, 1, 1),
            (x1, y0, -1, 1),
            (x0, y1, 1, -1),
            (x1, y1, -1, -1),
        ):
            draw.line([(cx, cy), (cx + dx * corner, cy)], fill=_INK, width=bracket + 2)
            draw.line([(cx, cy), (cx, cy + dy * corner)], fill=_INK, width=bracket + 2)

        age_display = int(round(float(face["age"])))
        label = f"{i + 1:02d} · {face['gender_label'].upper()} · ≈ {age_display} TUỔI"
        font, text_box = _fit_label_font(draw, label, base_size, max(40, width - 24 - 40))
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        pad_x = max(10, round(font.size * 0.55)) if hasattr(font, "size") else 10
        pad_y = max(6, round(font.size * 0.34)) if hasattr(font, "size") else 6
        pill_w = text_w + pad_x * 2
        pill_h = text_h + pad_y * 2

        lx0 = max(8, min(x0, width - pill_w - 8))
        ly0 = y0 - pill_h - max(6, line_width * 2)
        if ly0 < 8:
            ly0 = min(y0 + max(6, line_width * 2), height - pill_h - 8)
        ly0 = max(8, ly0)

        draw.rounded_rectangle(
            [lx0, ly0, lx0 + pill_w, ly0 + pill_h],
            radius=pill_h // 2,
            fill=color,
            outline=_INK,
            width=max(2, line_width // 2),
        )
        text_x = lx0 + pad_x - text_box[0]
        text_y = ly0 + pad_y - text_box[1]
        draw.text((text_x, text_y), label, font=font, fill=_INK)

    return canvas


def _encode_jpeg_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=_JPEG_QUALITY, optimize=True, progressive=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def analyze_image_bytes(data: bytes) -> dict[str, Any]:
    """Validate an image, detect faces and predict age/gender.

    Raises ``InvalidImageError``, ``ModelUnavailableError`` or ``FaceLensError``.
    """
    started = time.perf_counter()
    image = _open_image(data)
    image = _resize_for_inference(image)

    _ensure_loaded()

    with _state.infer_lock:
        candidates, detect_ms = _detect_faces(image, _state.detector)
        if candidates:
            faces, predict_ms = _predict_faces(image, candidates)
        else:
            faces, predict_ms = [], 0.0

    annotated_image: str | None = None
    if faces:
        annotated = _annotate(image, faces)
        annotated_image = _encode_jpeg_data_url(annotated)

    width, height = image.size
    total_ms = (time.perf_counter() - started) * 1000.0
    return {
        "faces": faces,
        "face_count": len(faces),
        "image": {"width": width, "height": height},
        "annotated_image": annotated_image,
        "timing_ms": {
            "detect": round(detect_ms, 1),
            "predict": round(predict_ms, 1),
            "total": round(total_ms, 1),
        },
        "model": {
            "name": "FaceAge ClientScan",
            "backbone": "DINOv3-ViT-L/16",
            "detector": "YuNet",
            "age_head": "CORAL ordinal regression (100 thresholds)",
            "gender_head": "Softmax classification (2 classes)",
            "crop_pad": CROP_PAD,
        },
    }
