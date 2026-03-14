"""Standalone prediction utilities for PlantCare AI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import tensorflow as tf
import yaml
from PIL import Image


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML config from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(model_path: Path) -> tf.keras.Model:
    """Load a trained Keras model."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return tf.keras.models.load_model(model_path)


def preprocess_image(image_path: Path, target_size: Tuple[int, int]) -> np.ndarray:
    """Load and preprocess an image for model inference."""
    image = Image.open(image_path).convert("RGB")
    image = image.resize(target_size)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def parse_prediction_label(label: str) -> Tuple[str, str]:
    """Split class label into plant and disease components."""
    if "___" in label:
        plant, disease = label.split("___", maxsplit=1)
    else:
        plant, disease = "Unknown", label
    return plant.replace("_", " "), disease.replace("_", " ")


def predict_image(
    model: tf.keras.Model,
    image_path: Path,
    class_names: list[str],
    target_size: Tuple[int, int] = (224, 224),
) -> Dict[str, Any]:
    """Run inference on one image and return structured prediction output."""
    input_tensor = preprocess_image(image_path, target_size)
    probs = model.predict(input_tensor, verbose=0)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    predicted_label = class_names[idx]
    plant, disease = parse_prediction_label(predicted_label)

    return {
        "predicted_class": predicted_label,
        "plant": plant,
        "disease": disease,
        "confidence": confidence,
    }


def main() -> None:
    """CLI for single-image inference."""
    parser = argparse.ArgumentParser(description="Predict plant disease from one image")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
        help="Path to configuration YAML",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional model path override",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = args.model or Path(config["paths"]["model_output"])
    model = load_model(model_path)

    result = predict_image(
        model=model,
        image_path=args.image,
        class_names=config["class_names"],
        target_size=(config["data"]["img_height"], config["data"]["img_width"]),
    )

    print(result)


if __name__ == "__main__":
    main()
