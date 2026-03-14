"""Training pipeline for PlantCare AI."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from src.dataset_loader import get_data_generators
from src.model import build_mobilenetv2_model

LOGGER = logging.getLogger(__name__)


def setup_logging() -> None:
    """Configure application logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_seed(seed: int) -> None:
    """Set global deterministic behavior where possible."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_paths(config: Dict[str, Any]) -> None:
    """Create required output directories if they do not exist."""
    for key in ["artifacts_dir", "logs_dir"]:
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)
    Path(config["paths"]["model_output"]).parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    Path(config["paths"]["best_model_output"]).parent.mkdir(
        parents=True,
        exist_ok=True,
    )


def save_history(
    history: tf.keras.callbacks.History,
    artifacts_dir: Path,
) -> None:
    """Persist training history as CSV and PNG plot."""
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(artifacts_dir / "training_history.csv", index=False)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history.get("accuracy", []), label="train_accuracy")
    plt.plot(history.history.get("val_accuracy", []), label="val_accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history.get("loss", []), label="train_loss")
    plt.plot(history.history.get("val_loss", []), label="val_loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(artifacts_dir / "training_curves.png", dpi=200)
    plt.close()


def main() -> None:
    """Train a transfer-learning model using dataset directories."""
    parser = argparse.ArgumentParser(
        description="Train PlantCare MobileNetV2 model"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
        help="Path to project YAML config",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    set_seed(config["seed"])
    ensure_paths(config)

    train_gen, val_gen, _ = get_data_generators(config)
    class_count = train_gen.num_classes
    expected_classes = len(config["class_names"])

    if class_count != expected_classes:
        LOGGER.warning(
            "Detected %d classes in data while config lists %d classes.",
            class_count,
            expected_classes,
        )

    model = build_mobilenetv2_model(
        num_classes=class_count,
        input_shape=(
            config["data"]["img_height"],
            config["data"]["img_width"],
            config["data"]["channels"],
        ),
        learning_rate=float(config["training"]["learning_rate"]),
        freeze_base=bool(config["training"]["freeze_base_layers"]),
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=int(config["training"]["early_stopping_patience"]),
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=float(config["training"]["reduce_lr_factor"]),
            patience=int(config["training"]["reduce_lr_patience"]),
            min_lr=float(config["training"]["min_lr"]),
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=config["paths"]["best_model_output"],
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
    ]

    LOGGER.info(
        "Starting training for up to %d epochs",
        config["training"]["epochs"],
    )
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=int(config["training"]["epochs"]),
        callbacks=callbacks,
        verbose=1,
    )

    final_model_path = Path(config["paths"]["model_output"])
    model.save(final_model_path)
    LOGGER.info("Saved final model to %s", final_model_path)

    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    save_history(history, artifacts_dir)

    class_indices_path = artifacts_dir / "class_indices.json"
    with class_indices_path.open("w", encoding="utf-8") as f:
        json.dump(train_gen.class_indices, f, indent=2)

    LOGGER.info("Saved class mapping to %s", class_indices_path)


if __name__ == "__main__":
    main()
