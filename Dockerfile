# syntax=docker/dockerfile:1
# FaceLens — Hugging Face Docker Space (CPU only)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/user/.cache/huggingface \
    FACELENS_EAGER_LOAD=1 \
    FACELENS_LOG_LEVEL=INFO \
    PORT=7860

# libgomp1 is required by ONNX Runtime; libglib2.0-0 is a common OpenCV dependency.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user \
    && mkdir -p /home/user/.cache/huggingface \
    && chown -R user:user /home/user/.cache

WORKDIR /app

COPY --chown=user:user requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user index.html ./
COPY --chown=user:user app ./app
COPY --chown=user:user assets ./assets
COPY --chown=user:user samples ./samples
COPY --chown=user:user models ./models

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=150s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=8).status == 200 else 1)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header"]
