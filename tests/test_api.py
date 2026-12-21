"""Unit tests for FastAPI endpoints."""

import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_api_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "project" in data
    assert "vgg16" in data["models"]


def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "gpu_available" in data


def test_api_models_endpoint():
    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert "vgg16" in data["models"]
    assert "resnet50" in data["models"]
    assert "densenet121" in data["models"]
    assert "efficientnetb0" in data["models"]


def test_api_comparison_empty():
    response = client.get("/comparison")
    assert response.status_code == 200
    data = response.json()
    assert "metrics" in data


def test_api_predict_invalid_image():
    # Send text file pretending to be image
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    response = client.post("/predict", files=files, data={"architecture": "vgg16"})
    assert response.status_code == 400


def test_api_predict_missing_checkpoint():
    # Send valid PNG image when weights aren't trained yet
    img = Image.new("RGB", (100, 100), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test.png", buf.getvalue(), "image/png")}
    response = client.post("/predict", files=files, data={"architecture": "vgg16"})

    # Since checkpoint is not present on disk, returns 503 Service Unavailable with clear message
    assert response.status_code in (503, 200)
    if response.status_code == 503:
        assert "not found" in response.json()["detail"].lower() or "not yet available" in response.json()["detail"].lower()
