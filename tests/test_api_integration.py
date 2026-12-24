"""End-to-end API tests with the real FaceAge model.

Skipped by default because they require the gated 1.2 GB ONNX weights. Run with:

    FACELENS_RUN_MODEL_TESTS=1 pytest -q tests/test_api_integration.py

The model must already be cached by huggingface_hub (or point FACEAGE_MODEL_PATH
at the ONNX file before starting pytest).
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("FACELENS_RUN_MODEL_TESTS") != "1",
    reason="Set FACELENS_RUN_MODEL_TESTS=1 to run tests that load the real 1.2 GB model.",
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        deadline = time.time() + 300
        health = {}
        while time.time() < deadline:
            health = test_client.get("/api/health").json()
            if health.get("status") == "ready":
                break
            if health.get("status") == "error":
                pytest.fail(f"Model failed to load: {health.get('error')}")
            time.sleep(0.5)
        else:
            pytest.fail("Timed out waiting for the model to become ready")
        yield test_client


def _upload(client, path: Path, mime: str = "image/jpeg"):
    with path.open("rb") as handle:
        return client.post("/api/analyze", files={"file": (path.name, handle, mime)})


def test_health_reports_ready_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["model"] == "FaceAge ClientScan"
    assert data["backbone"] == "DINOv3-ViT-L/16"
    assert data["detector"] == "YuNet"
    assert data["max_faces"] == 6
    assert isinstance(data["load_seconds"], (int, float))
    assert response.headers["cache-control"] == "no-store"


def test_index_and_static_files_have_security_headers(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "FaceLens" in page.text
    assert page.headers["content-security-policy"].startswith("default-src 'self'")
    assert "frame-ancestors 'self' https://huggingface.co" in page.headers["content-security-policy"]
    assert "x-frame-options" not in page.headers  # HF Space embeds the app in an iframe
    assert page.headers["x-content-type-options"] == "nosniff"
    assert page.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "camera=(self)" in page.headers["permissions-policy"]
    assert page.headers["cache-control"] == "no-cache"

    script = client.get("/assets/js/app.js")
    assert script.status_code == 200
    assert "FaceLens" in script.text
    assert client.get("/samples/sample-portrait.jpg").status_code == 200


def test_portrait_sample_returns_one_adult_male_face(client):
    response = _upload(client, SAMPLES / "sample-portrait.jpg")
    assert response.status_code == 200
    data = response.json()
    assert data["face_count"] == 1 == len(data["faces"])
    face = data["faces"][0]
    assert face["id"] == 1
    assert face["gender"] in {"male", "female"}
    assert face["gender_label"] in {"Nam", "Nữ"}
    assert 0.5 <= face["gender_confidence"] <= 1.0
    assert face["gender_uncertain"] is bool(face["gender_confidence"] < 0.65)
    assert 15 <= face["age"] <= 70  # sanity bound, not an accuracy claim
    assert 0.6 <= face["detection_confidence"] <= 1.0
    assert len(face["bbox"]) == 4
    x0, y0, x1, y1 = face["bbox"]
    assert 0 <= x0 < x1 <= data["image"]["width"]
    assert 0 <= y0 < y1 <= data["image"]["height"]

    annotated = data["annotated_image"]
    assert annotated.startswith("data:image/jpeg;base64,")
    jpeg = base64.b64decode(annotated.split(",", 1)[1])
    assert jpeg[:2] == b"\xff\xd8"  # JPEG SOI marker
    assert len(jpeg) > 10_000

    timing = data["timing_ms"]
    assert timing["predict"] > 0
    assert timing["total"] > 0
    assert timing["request"] >= timing["total"]
    assert data["model"]["crop_pad"] == 0.1


def test_group_sample_returns_three_faces_sorted_by_area(client):
    response = _upload(client, SAMPLES / "sample-group.jpg")
    assert response.status_code == 200
    data = response.json()
    assert data["face_count"] == len(data["faces"]) >= 2
    areas = [(f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]) for f in data["faces"]]
    assert areas == sorted(areas, reverse=True)
    assert [f["id"] for f in data["faces"]] == list(range(1, len(areas) + 1))
    assert all(isinstance(f["age"], (int, float)) for f in data["faces"])
    assert data["annotated_image"].startswith("data:image/jpeg;base64,")


def test_still_life_sample_has_no_fallback_prediction(client):
    response = _upload(client, SAMPLES / "sample-stilllife.jpg")
    assert response.status_code == 200
    data = response.json()
    assert data["face_count"] == 0
    assert data["faces"] == []
    assert data["annotated_image"] is None
    assert data["timing_ms"]["predict"] == 0.0


def test_invalid_image_is_rejected_with_json_error(client):
    response = client.post(
        "/api/analyze",
        files={"file": ("fake.jpg", b"not an image at all", "image/jpeg")},
    )
    assert response.status_code == 400
    payload = response.json()
    assert payload["error"]["code"] == "invalid_image"
    assert "Không đọc được ảnh" in payload["error"]["message"]


def test_empty_file_is_rejected(client):
    response = client.post(
        "/api/analyze",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_file"


def test_missing_file_field_returns_422_envelope(client):
    response = client.post("/api/analyze")
    assert response.status_code == 422
    payload = response.json()
    assert payload["error"]["code"] == "invalid_request"


def test_oversized_upload_returns_413(client):
    oversize = b"\xff" * (16 * 1024 * 1024 + 64)
    response = client.post(
        "/api/analyze",
        files={"file": ("huge.jpg", oversize, "image/jpeg")},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_unknown_api_route_returns_json_404(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_plain_health_alias(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.headers["cache-control"] == "no-store"


def test_platform_health_probes(client):
    for path in ("/kaithhealth", "/kaithheathcheck"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_cors_allows_static_space_origin(client):
    origin = "https://arsaic-facelens.hf.space"
    response = client.get("/api/health", headers={"Origin": origin})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == origin

    preflight = client.options(
        "/api/analyze",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == origin
    assert "POST" in preflight.headers.get("access-control-allow-methods", "")


def test_cors_rejects_unknown_origin(client):
    response = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") is None
