"""Unit tests that do not need the 1.2 GB FaceAge model."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app import inference


def _png_bytes(size: tuple[int, int] = (64, 48), mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, (120, 150, 180) if mode == "RGB" else (120, 150, 180, 255)).save(
        buffer, format="PNG"
    )
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# CORAL age decoding
# ---------------------------------------------------------------------------


def test_decode_age_neutral_logits_is_fifty():
    logits = np.zeros((1, 100), dtype=np.float32)
    assert inference._decode_age(logits)[0] == pytest.approx(50.0)


def test_decode_age_extremes_are_bounded():
    low = inference._decode_age(np.full((1, 100), -80.0, dtype=np.float32))[0]
    high = inference._decode_age(np.full((1, 100), 80.0, dtype=np.float32))[0]
    assert low == pytest.approx(0.0, abs=1e-6)
    assert high == pytest.approx(100.0, abs=1e-6)


def test_decode_age_is_ordinal_not_argmax():
    # One threshold crossing adds one year: age equals the number of crossed thresholds.
    logits = np.full((1, 100), -10.0, dtype=np.float32)
    logits[0, :40] = 10.0
    age = inference._decode_age(logits)[0]
    assert age == pytest.approx(40.0, abs=0.01)


def test_decode_age_supports_batches():
    logits = np.array(
        [
            np.full(100, -50.0),
            np.zeros(100),
            np.full(100, 50.0),
        ],
        dtype=np.float32,
    )
    ages = inference._decode_age(logits)
    assert ages.shape == (3,)
    assert ages[0] == pytest.approx(0.0, abs=1e-5)
    assert ages[1] == pytest.approx(50.0)
    assert ages[2] == pytest.approx(100.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Softmax gender decoding
# ---------------------------------------------------------------------------


def test_decode_gender_picks_larger_logit():
    logits = np.array([[2.0, 1.0], [1.0, 2.0], [0.0, 0.0]], dtype=np.float32)
    idx, conf = inference._decode_gender(logits)
    assert idx.tolist() == [0, 1, 0]  # class 0 = female, class 1 = male
    assert conf.shape == (3,)
    assert conf[0] == pytest.approx(1.0 / (1.0 + np.exp(-1.0)))
    assert conf[1] == pytest.approx(1.0 / (1.0 + np.exp(-1.0)))
    assert conf[2] == pytest.approx(0.5)
    assert np.all((conf >= 0.5) & (conf <= 1.0))


def test_decode_gender_handles_large_logits_without_overflow():
    logits = np.array([[1000.0, -1000.0], [-1000.0, 1000.0]], dtype=np.float32)
    idx, conf = inference._decode_gender(logits)
    assert idx.tolist() == [0, 1]
    assert np.allclose(conf, 1.0)


def test_gender_labels_are_vietnamese():
    assert inference.GENDER_LABELS == {"female": "Nữ", "male": "Nam"}


# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------


def test_preprocess_shape_dtype_and_normalisation():
    face = np.full((80, 60, 3), 127, dtype=np.uint8)
    tensor = inference._preprocess(face)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    # Mean-normalised mid-grey should stay small.
    assert abs(float(tensor.mean())) < 0.3
    expected = (127 / 255.0 - inference._MEAN) / inference._STD
    assert np.allclose(tensor[0, :, 0, 0], expected, atol=1e-5)


def test_preprocess_uses_imagenet_mean_std():
    face = np.zeros((32, 32, 3), dtype=np.uint8)
    tensor = inference._preprocess(face)
    expected = -inference._MEAN / inference._STD
    assert np.allclose(tensor[0, :, 0, 0], expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Image validation and resizing
# ---------------------------------------------------------------------------


def test_open_image_accepts_rgb_and_converts_rgba():
    rgb = inference._open_image(_png_bytes(mode="RGB"))
    assert rgb.mode == "RGB"
    assert rgb.size == (64, 48)

    rgba = inference._open_image(_png_bytes(mode="RGBA"))
    assert rgba.mode == "RGB"
    assert rgba.size == (64, 48)


def test_open_image_rejects_empty_garbage_and_tiny():
    with pytest.raises(inference.InvalidImageError):
        inference._open_image(b"")
    with pytest.raises(inference.InvalidImageError):
        inference._open_image(b"this is definitely not an image")
    with pytest.raises(inference.InvalidImageError):
        inference._open_image(_png_bytes(size=(8, 8)))


def test_open_image_applies_exif_orientation():
    image = Image.new("RGB", (80, 40), (200, 100, 50))
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees clockwise when displayed
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    opened = inference._open_image(buffer.getvalue())
    assert opened.size == (40, 80)


def test_resize_for_inference_only_shrinks_longest_side():
    small = Image.new("RGB", (800, 600))
    assert inference._resize_for_inference(small).size == (800, 600)
    large = Image.new("RGB", (4000, 2000))
    assert inference._resize_for_inference(large).size == (1600, 800)


def test_clamp_box_stays_inside_image():
    assert inference._clamp_box(-10, -5, 300, 200, 200, 100) == (0, 0, 200, 100, 200, 100)
    assert inference._clamp_box(10.4, 20.6, 30.2, 40.1, 200, 100) == (10, 21, 41, 61, 31, 40)


def test_health_snapshot_contract_keys():
    snapshot = inference.health_snapshot()
    assert snapshot["status"] in {"loading", "ready", "error"}
    assert snapshot["model"] == "FaceAge ClientScan"
    assert snapshot["max_faces"] == inference.MAX_FACES
