"""FaceLens on Streamlit Community Cloud.

Streamlit runs this file and serves the same polished single-page FaceLens UI
as a full-page custom component (``streamlit_component`` built at runtime from
``index.html`` + ``assets/`` + ``samples/``).  Inference (YuNet + FaceAge
ClientScan ONNX) runs in this Python process, so one public Streamlit URL is
the whole application: no separate API server, nothing for visitors to install.

Deploy settings on https://share.streamlit.io:
    Repository : ArsaicGH/facelens-age-gender  (branch main)
    Main file  : streamlit_app.py
    Secrets    : HF_TOKEN = "hf_..."   (read token of the HF account that
                                        accepted the FaceAge model terms)
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 16 * 1024 * 1024

st.set_page_config(
    page_title="FaceLens — Đoán tuổi & giới tính từ khuôn mặt",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _apply_streamlit_secrets() -> None:
    """Expose Streamlit Cloud secrets as environment variables.

    The inference engine reads HF_TOKEN (and optional model settings) from the
    environment at import time.  Values already present in the environment are
    never overwritten.
    """
    keys = (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_HOME",
        "FACEAGE_MODEL_PATH",
        "FACEAGE_MODEL_REPO",
        "FACEAGE_MODEL_FILE",
        "FACELENS_LOAD_TIMEOUT",
        "FACEAGE_MODEL_LOAD_SECONDS",
    )
    try:
        secrets = st.secrets
    except Exception:  # no secrets.toml locally — completely fine
        return
    for key in keys:
        try:
            value = secrets[key]
        except Exception:
            continue
        if value and not os.getenv(key):
            os.environ[key] = str(value)


_apply_streamlit_secrets()
os.environ.setdefault("ORT_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

from app import inference  # noqa: E402  (after environment setup)
from app.inference import FaceLensError  # noqa: E402

logger = logging.getLogger("facelens.streamlit")
logging.basicConfig(
    level=getattr(logging, os.getenv("FACELENS_LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

HIDE_CHROME_CSS = """
<style>
  header[data-testid="stHeader"],
  [data-testid="stToolbar"],
  [data-testid="stDecoration"],
  [data-testid="stStatusWidget"],
  #MainMenu,
  footer {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
  }
  [data-testid="stAppViewContainer"] {
    background: #f3eee4 !important;
  }
  [data-testid="stMain"] {
    padding: 0 !important;
  }
  .stMainBlockContainer,
  .block-container,
  [data-testid="stMainBlockContainer"] {
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100% !important;
  }
  [data-testid="stVerticalBlock"] {
    gap: 0 !important;
  }
  [data-testid="stElementContainer"]:has(iframe[title*="facelens"]) {
    margin: 0 !important;
    width: 100% !important;
  }
  iframe[title*="facelens"] {
    display: block;
    width: 100% !important;
    border: 0 !important;
  }
</style>
"""


@st.cache_resource(show_spinner=False)
def _build_component_dir() -> str:
    """Copy the front-end into a temp directory served by Streamlit.

    Asset URLs are rewritten to relative paths (the component lives under
    /component/...) and the Streamlit bridge script is injected before app.js.
    """
    target = Path(tempfile.mkdtemp(prefix="facelens-component-"))
    shutil.copytree(ROOT / "assets", target / "assets")
    shutil.copytree(ROOT / "samples", target / "samples")

    html = (ROOT / "index.html").read_text(encoding="utf-8")
    for old, new in (
        ('href="/assets/', 'href="assets/'),
        ('src="/assets/', 'src="assets/'),
        ('href="/samples/', 'href="samples/'),
        ('src="/samples/', 'src="samples/'),
    ):
        html = html.replace(old, new)

    config_tag = '<script src="assets/js/config.js"></script>'
    if config_tag not in html:
        raise RuntimeError("index.html is missing the config.js script tag")
    html = html.replace(
        config_tag,
        config_tag + '\n  <script src="assets/js/streamlit-bridge.js"></script>',
        1,
    )
    (target / "index.html").write_text(html, encoding="utf-8")
    return str(target)


facelens_component = components.declare_component(
    "facelens", path=_build_component_dir()
)


def _error_payload(request_id: str, code: str, message: str, status: int) -> dict:
    return {
        "request_id": request_id,
        "ok": False,
        "error": {"code": code, "message": message, "status": status},
    }


def _analyze(request_id: str, data_url: object) -> dict:
    """Decode the component's data URL and run the shared inference engine."""
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        return _error_payload(
            request_id,
            "invalid_image",
            "Không đọc được ảnh này. Hãy thử ảnh JPG, PNG hoặc WEBP khác.",
            400,
        )
    try:
        encoded = data_url.split(",", 1)[1]
        raw = base64.b64decode(encoded, validate=True)
    except (IndexError, ValueError, binascii.Error):
        return _error_payload(
            request_id,
            "invalid_image",
            "Không đọc được ảnh này. Hãy thử ảnh JPG, PNG hoặc WEBP khác.",
            400,
        )
    if not raw:
        return _error_payload(
            request_id, "empty_file", "Tệp ảnh trống. Hãy chọn ảnh khác.", 400
        )
    if len(raw) > MAX_UPLOAD_BYTES:
        return _error_payload(
            request_id,
            "file_too_large",
            "Ảnh vượt quá giới hạn 12 MB. Hãy chọn ảnh nhỏ hơn.",
            413,
        )

    started = time.perf_counter()
    try:
        result = inference.analyze_image_bytes(raw)
    except FaceLensError as exc:
        return _error_payload(request_id, exc.code, exc.message, exc.status_code)
    except Exception as exc:  # noqa: BLE001 - never leak internals to the page
        logger.error("Inference error: %s", type(exc).__name__)
        return _error_payload(
            request_id,
            "inference_failed",
            "Đã xảy ra lỗi khi phân tích ảnh. Vui lòng thử lại.",
            500,
        )
    result["timing_ms"]["request"] = round((time.perf_counter() - started) * 1000.0, 1)
    return {"request_id": request_id, "ok": True, "data": result}


def _maybe_retry_model_load() -> None:
    """Retry a failed model download at most once a minute (health pings)."""
    snapshot = inference.health_snapshot()
    if snapshot.get("status") == "error":
        last_retry = float(st.session_state.get("facelens_retry_at", 0.0))
        if time.time() - last_retry > 60:
            st.session_state["facelens_retry_at"] = time.time()
            inference.start_loading(force=True)
    else:
        inference.start_loading()


def main() -> None:
    st.markdown(HIDE_CHROME_CSS, unsafe_allow_html=True)
    _maybe_retry_model_load()

    if "facelens_last_id" not in st.session_state:
        st.session_state["facelens_last_id"] = ""
    if "facelens_result" not in st.session_state:
        st.session_state["facelens_result"] = None

    value = facelens_component(
        health=inference.health_snapshot(),
        result=st.session_state["facelens_result"],
        key="facelens",
        default=None,
    )

    if isinstance(value, dict):
        value_id = str(value.get("id") or "")
        kind = value.get("kind")
        if value_id and value_id != st.session_state["facelens_last_id"] and kind in ("analyze", "health"):
            st.session_state["facelens_last_id"] = value_id
            if kind == "analyze":
                st.session_state["facelens_result"] = _analyze(
                    value_id, value.get("data_url")
                )
            st.rerun()


main()
