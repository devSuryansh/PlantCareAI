"""Model evaluation script for PlantCare AI."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.dataset_loader import get_data_generators

LOGGER = logging.getLogger(__name__)


def setup_logging() -> None:
    """Configure application logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_labels: List[str],
    output_path: Path,
) -> None:
    """Save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, cmap="Blues", square=True, cbar=True)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    """Evaluate trained model on the test split."""
    parser = argparse.ArgumentParser(description="Evaluate PlantCare model")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional explicit model path",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    model_path = args.model or Path(config["paths"]["model_output"])
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    _, _, test_gen = get_data_generators(config)
    model = tf.keras.models.load_model(model_path)

    probabilities = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = test_gen.classes

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    class_labels = list(test_gen.class_indices.keys())
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_labels,
        output_dict=True,
        zero_division=0,
    )

    with (artifacts_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with (artifacts_dir / "classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        class_labels=class_labels,
        output_path=artifacts_dir / "confusion_matrix.png",
    )

    LOGGER.info("Evaluation metrics: %s", metrics)


if __name__ == "__main__":
    main()
