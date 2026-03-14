"""API tests for PlantCare AI."""

from __future__ import annotations

import io
import os
from typing import Any

import numpy as np
from PIL import Image

from api.app import create_app


class DummyModel:
    """Simple model stub for deterministic API tests."""

    def predict(self, _input_tensor: np.ndarray, verbose: int = 0) -> np.ndarray:
        scores = np.zeros((1, 38), dtype=np.float32)
        scores[0, 30] = 0.96
        return scores


def create_test_image_bytes() -> bytes:
    """Create an in-memory RGB image for upload tests."""
    image = Image.new("RGB", (224, 224), color=(110, 180, 120))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    stream.seek(0)
    return stream.read()


def test_health_endpoint() -> None:
    """Health endpoint should respond with status ok."""
    app = create_app()
    client = app.test_client()

    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_predict_endpoint_success(monkeypatch: Any) -> None:
    """Predict endpoint should return structured JSON for valid image uploads."""
    os.environ["PLANTCARE_SKIP_MODEL_LOAD"] = "1"

    from api import app as app_module

    app_module._MODEL = DummyModel()
    app_module._CLASS_NAMES = [f"Class_{i}" for i in range(38)]
    app_module._CLASS_NAMES[30] = "Tomato___Late_blight"

    app = create_app()
    client = app.test_client()

    image_bytes = create_test_image_bytes()
    response = client.post(
        "/predict",
        data={"image": (io.BytesIO(image_bytes), "leaf.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["plant"] == "Tomato"
    assert payload["disease"] == "Late blight"
    assert payload["confidence"] > 0.9


def test_predict_endpoint_missing_file() -> None:
    """Predict endpoint should reject requests without image file."""
    app = create_app()
    client = app.test_client()

    response = client.post("/predict", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
