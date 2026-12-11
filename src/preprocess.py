"""Prepare the MNIST inputs for the paper's 28 × 28 FE-PS simulation."""

import argparse
import json
import platform
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.datasets import MNIST


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "mnist_preprocessing.toml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "processed_data" / "mnist"


def load_settings(path: Path) -> dict:
    with path.open("rb") as stream:
        settings = tomllib.load(stream)

    if settings.keys() != {"threshold", "foreground_levels", "seed"}:
        raise ValueError("The config must define threshold, foreground_levels and seed")

    threshold = settings["threshold"]
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a number in [0, 1]")

    levels = np.asarray(settings["foreground_levels"], dtype=np.float32)
    if levels.shape != (4,) or not np.all((levels > 0) & (levels <= 1)):
        raise ValueError("foreground_levels must contain four brightness values in (0, 1]")
    if np.unique(levels).size != levels.size:
        raise ValueError("foreground_levels must be distinct")

    seed = settings["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return settings


def normalize(images: np.ndarray) -> np.ndarray:
    """Convert uint8 MNIST pixels to float32 values in [0, 1]."""
    normalized = images.astype(np.float32)
    normalized /= np.float32(255)
    return normalized


def randomize_foreground(
    normalized: np.ndarray, *, threshold: float, foreground_levels: list[float], seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the randomized image and the mask used to select its foreground."""
    foreground = normalized > threshold
    values = np.asarray(foreground_levels, dtype=np.float32)
    rng = np.random.Generator(np.random.PCG64(seed))

    randomized = np.zeros(normalized.shape, dtype=np.float32)
    choices = rng.integers(values.size, size=np.count_nonzero(foreground))
    randomized[foreground] = values[choices]
    return randomized, foreground


def load_split(*, train: bool) -> tuple[np.ndarray, np.ndarray]:
    dataset = MNIST(root=DATA_ROOT, train=train, download=False)
    images, labels = dataset.data.numpy(), dataset.targets.numpy()
    expected_count = 60_000 if train else 10_000
    if images.shape != (expected_count, 28, 28) or images.dtype != np.uint8:
        raise ValueError(f"Unexpected MNIST image shape or dtype: {images.shape}, {images.dtype}")
    if labels.shape != (expected_count,) or labels.dtype != np.int64:
        raise ValueError(f"Unexpected MNIST label shape or dtype: {labels.shape}, {labels.dtype}")
    return images, labels


def prepare(settings: dict, output: Path) -> None:
    output = output.resolve()
    if output.is_relative_to(DATA_ROOT.resolve()):
        raise ValueError("The output directory must be outside the raw data directory")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output directory.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp_dir:
        staging = Path(temp_dir) / output.name
        staging.mkdir()

        train_raw, train_labels = load_split(train=True)
        np.savez_compressed(staging / "train.npz", images=normalize(train_raw), labels=train_labels)

        test_raw, test_labels = load_split(train=False)
        test_images, foreground = randomize_foreground(normalize(test_raw), **settings)
        np.savez_compressed(
            staging / "test.npz", images=test_images, labels=test_labels, foreground_mask=foreground
        )

        metadata = {
            "dataset": "MNIST",
            "paper_doi": "10.1038/s41467-025-67103-x",
            "source_directory": "data/MNIST/raw",
            "settings": settings,
            "sampling": {
                "generator": "NumPy PCG64",
                "distribution": "independent discrete uniform",
                "pixel_order": "test image order, row-major within each image",
            },
            "splits": {
                "train": {"file": "train.npz", "count": len(train_labels), "operation": "normalize"},
                "test": {
                    "file": "test.npz",
                    "count": len(test_labels),
                    "operation": "normalize, threshold, then sample foreground brightness",
                },
            },
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
            },
        }
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)

    print(f"MNIST: {len(train_labels):,} training and {len(test_labels):,} test images saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="TOML preprocessing settings")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New output directory")
    args = parser.parse_args()
    try:
        prepare(load_settings(args.config), args.output)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

