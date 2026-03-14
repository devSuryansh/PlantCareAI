"""Dataset loading and augmentation utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing.image import DirectoryIterator

LOGGER = logging.getLogger(__name__)


def get_data_generators(
    config: Dict,
) -> Tuple[DirectoryIterator, DirectoryIterator, DirectoryIterator]:
    """Create train, validation, and test generators from directories."""
    data_cfg = config["data"]
    paths_cfg = config["paths"]

    img_size = (data_cfg["img_height"], data_cfg["img_width"])
    batch_size = data_cfg["batch_size"]
    dataset_root = Path(paths_cfg["processed_data_dir"])

    train_dir = dataset_root / "train"
    val_dir = dataset_root / "validation"
    test_dir = dataset_root / "test"

    for required_dir in [train_dir, val_dir, test_dir]:
        if not required_dir.exists():
            raise FileNotFoundError(
                f"Dataset split directory not found: {required_dir}"
            )

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.15,
        zoom_range=0.2,
        brightness_range=(0.8, 1.2),
        horizontal_flip=True,
        fill_mode="nearest",
    )

    eval_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        directory=str(train_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )

    validation_generator = eval_datagen.flow_from_directory(
        directory=str(val_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    test_generator = eval_datagen.flow_from_directory(
        directory=str(test_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    LOGGER.info(
        "Class count from generators: %d",
        len(train_generator.class_indices),
    )

    return train_generator, validation_generator, test_generator
