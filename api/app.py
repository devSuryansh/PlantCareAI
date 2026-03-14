"""Flask API for PlantCare AI inference."""

from __future__ import annotations

import io
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import tensorflow as tf
import yaml
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import parse_prediction_label  # noqa: E402

LOGGER = logging.getLogger(__name__)
_MODEL: tf.keras.Model | None = None
_CLASS_NAMES: list[str] = []
_CONFIG: Dict[str, Any] = {}


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load project configuration from YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging() -> None:
    """Set up runtime logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _load_model_if_needed() -> None:
    """Lazy-load model and class names for inference."""
    global _MODEL, _CLASS_NAMES

    if not _CLASS_NAMES:
        _CLASS_NAMES = _CONFIG.get("class_names", [])

    if os.getenv("PLANTCARE_SKIP_MODEL_LOAD") == "1":
        return

    if _MODEL is None:
        model_path = ROOT_DIR / _CONFIG["paths"]["model_output"]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {model_path}. Train the model or provide the file first."
            )
        _MODEL = tf.keras.models.load_model(model_path)
        LOGGER.info("Loaded model from %s", model_path)


def _preprocess_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode and preprocess image bytes for model prediction."""
    img_height = int(_CONFIG["data"]["img_height"])
    img_width = int(_CONFIG["data"]["img_width"])

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((img_width, img_height))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def create_app(config_path: Path | None = None) -> Flask:
    """Create and configure Flask application."""
    setup_logging()

    global _CONFIG
    config_file = config_path or (ROOT_DIR / "config/config.yaml")
    _CONFIG = load_config(config_file)

    app = Flask(
        __name__,
        template_folder=str(ROOT_DIR / "web/templates"),
        static_folder=str(ROOT_DIR / "web/static"),
    )

    @app.route("/", methods=["GET"])
    def index() -> Any:
        return render_template("index.html")

    @app.route("/health", methods=["GET"])
    def health() -> Any:
        return jsonify({"status": "ok", "service": "PlantCare AI API"}), 200

    @app.route("/predict", methods=["POST"])
    def predict() -> Any:
        try:
            if "image" not in request.files:
                return jsonify({"error": "No image file found. Use 'image' in form-data."}), 400

            file = request.files["image"]
            if file.filename == "":
                return jsonify({"error": "Empty filename provided."}), 400

            image_bytes = file.read()
            if not image_bytes:
                return jsonify({"error": "Uploaded file is empty."}), 400

            _load_model_if_needed()
            if _MODEL is None:
                return jsonify({"error": "Model is unavailable in current runtime."}), 503

            input_tensor = _preprocess_image_from_bytes(image_bytes)
            probabilities = _MODEL.predict(input_tensor, verbose=0)[0]

            pred_index = int(np.argmax(probabilities))
            confidence = float(probabilities[pred_index])
            class_label = _CLASS_NAMES[pred_index]
            plant, disease = parse_prediction_label(class_label)

            return (
                jsonify(
                    {
                        "plant": plant,
                        "disease": disease,
                        "predicted_class": class_label,
                        "confidence": round(confidence, 6),
                    }
                ),
                200,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Prediction failed")
            return jsonify({"error": str(exc)}), 500

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(
        host=_CONFIG["api"]["host"],
        port=int(_CONFIG["api"]["port"]),
        debug=bool(_CONFIG["api"]["debug"]),
    )
