"""Download the gated FaceAge ClientScan ONNX weights into ./models.

Used as a build step on container platforms that keep the built image but have
an ephemeral, read-only runtime filesystem (for example Leapcell):

    pip install -r requirements.txt && python scripts/download_model.py

Requires HF_TOKEN (or HF_HUB_TOKEN / a logged-in `hf auth login`) for the
account that has accepted the model terms. The token is never printed.

If the build platform cannot run this step, the app still works: it downloads
the same file at runtime into the writable cache (HF_HOME, or /tmp fallback).
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_ID = os.getenv("FACEAGE_MODEL_REPO", "TrungTran/faceage_ClientScan")
FILENAME = os.getenv("FACEAGE_MODEL_FILE", "faceage_dino_fp32.onnx")
TARGET_DIR = Path(os.getenv("FACEAGE_MODEL_DIR", str(ROOT / "models")))
TARGET = TARGET_DIR / FILENAME
MIN_BYTES = 500 * 1024 * 1024  # the fp32 ONNX file is ~1.16 GB


def _redact(text: str) -> str:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        text = text.replace(token, "***")
    return re.sub(r"hf_[A-Za-z0-9]{8,}", "hf_***", text)


def main() -> int:
    if TARGET.is_file() and TARGET.stat().st_size >= MIN_BYTES:
        size_mb = TARGET.stat().st_size / (1024 * 1024)
        print(f"Model already present: {TARGET} ({size_mb:.1f} MB)")
        return 0

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None
    if not token:
        print(
            "HF_TOKEN is not set. Add the HF_TOKEN environment variable (read token "
            "for the account that accepted the model terms) or let the app download "
            "the model at runtime.",
            file=sys.stderr,
        )
        return 1

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub is not installed. Run pip install -r requirements.txt first.", file=sys.stderr)
        return 1

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID}/{FILENAME} into {TARGET_DIR} ...")
    try:
        downloaded = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=FILENAME,
                token=token,
                local_dir=str(TARGET_DIR),
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Download failed: {_redact(f'{type(exc).__name__}: {exc}')[:800]}", file=sys.stderr)
        return 1

    if downloaded.resolve() != TARGET.resolve():
        shutil.copy2(downloaded, TARGET)
    # hf_hub_download(local_dir=...) keeps metadata under <local_dir>/.cache;
    # it is not needed at runtime.
    shutil.rmtree(TARGET_DIR / ".cache", ignore_errors=True)

    if not TARGET.is_file() or TARGET.stat().st_size < MIN_BYTES:
        print("Downloaded file is missing or unexpectedly small.", file=sys.stderr)
        return 1
    size_mb = TARGET.stat().st_size / (1024 * 1024)
    print(f"Model ready: {TARGET} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
