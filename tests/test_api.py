import io

from fastapi.testclient import TestClient
from PIL import Image

from app import app


def test_health():
    c = TestClient(app)
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_datasets():
    c = TestClient(app)
    r = c.get("/datasets")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_predict_image_accepts_png_or_503():
    c = TestClient(app)
    img = Image.new("RGB", (16, 16), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    r = c.post("/predict_image", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code in (200, 503)


def test_predict_image_invalid_type_422():
    c = TestClient(app)
    r = c.post("/predict_image", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 422
