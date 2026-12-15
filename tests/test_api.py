import base64
import cv2
import numpy as np
from fastapi.testclient import TestClient

from api import MAX_UPLOAD, app

client = TestClient(app)


def _blank_jpeg_bytes(w=120, h=120):
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_encode_endpoint_ok():
    resp = client.post("/encode", json={"text": "cześć", "width": 24, "rows": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert "unicode" in body and "pef" in body and body["skipped"] == []


def test_encode_endpoint_validation_error():
    resp = client.post("/encode", json={"text": "abc", "width": 1})
    assert resp.status_code == 422


def test_decode_rejects_non_image():
    resp = client.post("/decode", files={"file": ("not_img.jpg", b"to nie obraz", "image/jpeg")})
    assert resp.status_code == 400


def test_decode_rejects_oversized_file():
    too_big = b"x" * (MAX_UPLOAD + 1)
    resp = client.post("/decode", files={"file": ("big.png", too_big, "image/png")})
    assert resp.status_code == 413


def test_decode_returns_422_on_empty_image():
    resp = client.post("/decode", files={"file": ("empty.jpg", _blank_jpeg_bytes(), "image/jpeg")})
    assert resp.status_code == 422