"""FastAPI application for FaceLens.

Serves the custom single-page UI and two JSON endpoints:
  GET  /api/health   -> model loading state
  POST /api/analyze  -> multipart image -> faces + annotated image
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__, inference
from .inference import FaceLensError, FileTooLargeError, ModelUnavailableError

logger = logging.getLogger("facelens")

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLES_DIR = BASE_DIR / "samples"
INDEX_FILE = BASE_DIR / "index.html"

MAX_UPLOAD_BYTES = int(os.getenv("FACELENS_MAX_UPLOAD_BYTES", str(16 * 1024 * 1024)))
EAGER_LOAD = os.getenv("FACELENS_EAGER_LOAD", "1") != "0"

# Browser origins allowed to call the API cross-origin. Same-origin requests
# (the default single-service deployment) do not need CORS at all; these are
# for the static Hugging Face Space front-end and local static previews.
DEFAULT_ALLOWED_ORIGINS = (
    "https://arsaic-facelens.hf.space,"
    "http://127.0.0.1:8000,http://localhost:8000,"
    "http://127.0.0.1:4173,http://localhost:4173"
)
ALLOWED_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("FACELENS_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS).split(",")
    if origin.strip()
]


def _configure_logging() -> None:
    level = os.getenv("FACELENS_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    _configure_logging()
    logger.info("Starting FaceLens %s (eager_load=%s)", __version__, EAGER_LOAD)
    if EAGER_LOAD:
        inference.start_loading()
    yield
    logger.info("FaceLens stopped")


app = FastAPI(
    title="FaceLens",
    version=__version__,
    description="Age & gender estimation from faces — Lab 01 demo.",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1200, compresslevel=5)


CSP_POLICY = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: mediastream:; "
    "font-src 'self'; "
    "style-src 'self'; "
    "script-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'self'; "
    # The app is hosted on Hugging Face Spaces, whose Space page embeds the
    # direct URL in an iframe. Allow only huggingface.co and ourselves.
    "frame-ancestors 'self' https://huggingface.co https://*.huggingface.co https://hf.co https://*.hf.co"
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    # No X-Frame-Options: it cannot allowlist huggingface.co. Framing is
    # restricted by CSP frame-ancestors above instead.
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy", "camera=(self), microphone=(), geolocation=(), payment=()"
    )
    response.headers.setdefault("Content-Security-Policy", CSP_POLICY)
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    path = request.url.path
    if path.startswith("/api/") or path in {"/health", "/kaithhealth", "/kaithheathcheck"}:
        response.headers["Cache-Control"] = "no-store"
    elif path == "/" or path.endswith(".html"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# Added after the headers middleware so CORS is the outermost layer and its
# headers are present on error responses too (including 400/413/500).
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
    allow_credentials=False,
    max_age=600,
)


# ---------------------------------------------------------------------------
# Error handling — every API error has the same JSON shape.
# ---------------------------------------------------------------------------

def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(FaceLensError)
async def facelens_error_handler(_: Request, exc: FaceLensError):
    return _error(exc.status_code, exc.code, exc.message)


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        return _error(404, "not_found", "Không tìm thấy đường dẫn này.")
    if exc.status_code == 405:
        return _error(405, "method_not_allowed", "Phương thức không được hỗ trợ.")
    return _error(exc.status_code, "http_error", "Yêu cầu không hợp lệ.")


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, __: RequestValidationError):
    return _error(422, "invalid_request", "Yêu cầu không hợp lệ. Hãy chọn một ảnh và thử lại.")


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception):
    logger.error("Unhandled error: %s", type(exc).__name__)
    return _error(
        500,
        "internal_error",
        "Đã xảy ra lỗi ngoài dự kiến. Vui lòng thử lại sau.",
    )


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health() -> dict:
    return inference.health_snapshot()


@app.get("/health", include_in_schema=False)
def health_alias() -> dict:
    """Plain /health alias for generic probes and uptime monitors."""
    return inference.health_snapshot()


@app.get("/kaithhealth", include_in_schema=False)
@app.get("/kaithheathcheck", include_in_schema=False)
def platform_health() -> dict:
    """Minimal liveness probe used by Leapcell's container gateway."""
    return {"status": "ok"}


async def _read_upload(file: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise FileTooLargeError(
                    "Ảnh vượt quá giới hạn 12 MB. Hãy chọn ảnh nhỏ hơn.",
                    code="file_too_large",
                )
            chunks.append(chunk)
    finally:
        await file.close()
    if total == 0:
        raise FaceLensError(
            "Tệp ảnh trống. Hãy chọn ảnh khác.", code="empty_file", status_code=400
        )
    return b"".join(chunks)


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    started = time.perf_counter()
    data = await _read_upload(file)
    try:
        result = await run_in_threadpool(inference.analyze_image_bytes, data)
    except FaceLensError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("Inference error: %s", type(exc).__name__)
        raise FaceLensError(
            "Đã xảy ra lỗi khi phân tích ảnh. Vui lòng thử lại.",
            code="inference_failed",
            status_code=500,
        ) from exc
    result["timing_ms"]["request"] = round((time.perf_counter() - started) * 1000.0, 1)
    return JSONResponse(result)


# ---------------------------------------------------------------------------
# Static front-end
# ---------------------------------------------------------------------------

app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(str(INDEX_FILE), media_type="text/html; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    icon = ASSETS_DIR / "img" / "favicon.ico"
    if icon.is_file():
        return FileResponse(str(icon), media_type="image/x-icon")
    return FileResponse(str(ASSETS_DIR / "img" / "favicon.svg"), media_type="image/svg+xml")


# Keep a reference so linters do not flag ModelUnavailableError as unused; it is
# part of the public error contract handled by ``facelens_error_handler``.
_ = ModelUnavailableError
