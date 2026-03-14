"""Dataset preparation utilities for PlantCare AI."""

from __future__ import annotations

import argparse
import logging
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)


@dataclass
class SplitConfig:
    """Configuration for dataset splitting."""

    train_size: float = 0.70
    val_size: float = 0.15
    test_size: float = 0.15
    random_seed: int = 42


def setup_logging() -> None:
    """Configure basic logging for CLI usage."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_global_seed(seed: int) -> None:
    """Set seeds for reproducibility across Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def validate_split_ratios(config: SplitConfig) -> None:
    """Validate that split ratios sum to 1.0."""
    total = config.train_size + config.val_size + config.test_size
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")


def get_image_paths_by_class(raw_dir: Path) -> Dict[str, List[Path]]:
    """Collect image file paths grouped by class directory."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    class_to_files: Dict[str, List[Path]] = {}
    for class_dir in sorted(raw_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        files = [
            p
            for p in class_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        if files:
            class_to_files[class_dir.name] = files

    if not class_to_files:
        raise RuntimeError(f"No class folders with images found in {raw_dir}")

    return class_to_files


def split_dataset(
    raw_dir: Path,
    output_dir: Path,
    split_config: SplitConfig,
) -> Tuple[int, int, int]:
    """Split dataset into train/validation/test directories with stratification."""
    validate_split_ratios(split_config)
    set_global_seed(split_config.random_seed)

    class_to_files = get_image_paths_by_class(raw_dir)

    all_files: List[Path] = []
    labels: List[str] = []
    for label, paths in class_to_files.items():
        all_files.extend(paths)
        labels.extend([label] * len(paths))

    LOGGER.info("Found %d images across %d classes", len(all_files), len(class_to_files))

    train_files, temp_files, train_labels, temp_labels = train_test_split(
        all_files,
        labels,
        test_size=(1.0 - split_config.train_size),
        stratify=labels,
        random_state=split_config.random_seed,
        shuffle=True,
    )

    val_ratio_adjusted = split_config.val_size / (split_config.val_size + split_config.test_size)

    val_files, test_files, val_labels, test_labels = train_test_split(
        temp_files,
        temp_labels,
        test_size=(1.0 - val_ratio_adjusted),
        stratify=temp_labels,
        random_state=split_config.random_seed,
        shuffle=True,
    )

    for split_name, files, split_labels in [
        ("train", train_files, train_labels),
        ("validation", val_files, val_labels),
        ("test", test_files, test_labels),
    ]:
        for src_path, label in zip(files, split_labels):
            destination_dir = output_dir / split_name / label
            destination_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, destination_dir / src_path.name)

    _log_class_balance("train", train_labels)
    _log_class_balance("validation", val_labels)
    _log_class_balance("test", test_labels)

    return len(train_files), len(val_files), len(test_files)


def _log_class_balance(split_name: str, labels: List[str]) -> None:
    counts = Counter(labels)
    LOGGER.info(
        "%s split | classes=%d | min=%d | max=%d | total=%d",
        split_name,
        len(counts),
        min(counts.values()),
        max(counts.values()),
        sum(counts.values()),
    )


def main() -> None:
    """CLI entry point for dataset splitting."""
    parser = argparse.ArgumentParser(description="Split PlantVillage raw data into train/val/test.")
    parser.add_argument("--raw_dir", type=Path, required=True, help="Path to class-wise raw dataset")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("dataset"),
        help="Output dataset root with train/validation/test folders",
    )
    parser.add_argument("--train", type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--test", type=float, default=0.15, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    setup_logging()

    split_config = SplitConfig(
        train_size=args.train,
        val_size=args.val,
        test_size=args.test,
        random_seed=args.seed,
    )

    train_count, val_count, test_count = split_dataset(args.raw_dir, args.output_dir, split_config)
    LOGGER.info("Split complete | train=%d validation=%d test=%d", train_count, val_count, test_count)


if __name__ == "__main__":
    main()
