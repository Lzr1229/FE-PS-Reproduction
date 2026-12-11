"""Fashion-MNIST with a 784 x 10, 16-state FE-PS array and a software control."""

import argparse
import csv
import hashlib
import json
import platform
import tempfile
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import openpyxl
import torchvision
from threadpoolctl import threadpool_limits
from torchvision.datasets import FashionMNIST


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "fashion_recognition.toml"
DEFAULT_OUTPUT = ROOT / "results" / "fashion_recognition"
SOURCE = ROOT / "41467_2025_67103_MOESM5_ESM.xlsx"
CALIBRATION_LIGHT = 54.0  # mW/cm², Figure 5f


def calibration():
    """Use the measured 20 s voltage of each state at the calibrated light intensity."""
    book = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    try:
        header, *rows = book["Fig. 5f"].values
    finally:
        book.close()
    states = np.array([row[17] for row in rows[:16]])
    if not np.array_equal(states, np.arange(1, 17)):
        raise ValueError("Expected Figure 5f states 1 through 16")
    for state in states:
        if header[state] != f"Voltage (V) State {state}":
            raise ValueError("Unexpected voltage column order in Figure 5f")
    sample = min(rows, key=lambda row: abs(row[0] - 20.0))
    voltage = np.array(sample[1:17], dtype=np.float64)
    responsivity = np.array([row[18] for row in rows[:16]], dtype=np.float64)
    if not np.all(np.diff(voltage) < 0) or not np.all(np.diff(responsivity) < 0):
        raise ValueError("Expected descending measured voltages and responsivities")
    offset = voltage - CALIBRATION_LIGHT * responsivity
    return sample[0], responsivity, offset, voltage


def load_split(train, threshold):
    dataset = FashionMNIST(root=ROOT / "data", train=train, download=False)
    size = 60_000 if train else 10_000
    raw = dataset.data.numpy()
    labels = dataset.targets.numpy()
    if raw.shape != (size, 28, 28) or raw.dtype != np.uint8:
        raise ValueError("Expected the official Fashion-MNIST image split")
    if labels.shape != (size,) or not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("Unexpected Fashion-MNIST labels")
    pixels = (raw.reshape(size, 784) > threshold * 255).astype(np.float32)
    return pixels, labels


def program_states(target_v, boundaries):
    """Map a continuous voltage target to the nearest measured state, numbered 1 to 16."""
    return (16 - np.searchsorted(boundaries, target_v)).astype(np.uint8)


def gradient(batch, labels, weights):
    logits = batch @ weights.T
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    probabilities[np.arange(len(labels)), labels] -= 1
    return (probabilities.T @ batch) / len(labels)


def fit(settings, train, test, levels):
    images, labels = train
    test_images, test_labels = test
    rng = np.random.default_rng(settings["seed"])
    levels = levels.astype(np.float32)
    ascending = levels[::-1]
    boundaries = (ascending[:-1] + ascending[1:]) / 2
    # The two classifiers start from the same matrix and see the same batches.
    initial = np.full((10, 784), levels[np.argmin(np.abs(levels))], dtype=np.float32)
    software = initial.copy()
    target_v = initial.copy()
    programmed = initial.copy()
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        order = rng.permutation(len(images))
        for start in range(0, len(order), settings["batch_size"]):
            indices = order[start:start + settings["batch_size"]]
            batch, targets = images[indices], labels[indices]
            software -= settings["learning_rate"] * gradient(batch, targets, software)
            # Straight-through update. Retain the sub-state residual in the controller.
            target_v -= settings["learning_rate"] * gradient(batch, targets, programmed)
            np.clip(target_v, levels[-1], levels[0], out=target_v)
            states = program_states(target_v, boundaries)
            programmed = levels[states - 1]

        sw_pred = (test_images @ software.T).argmax(axis=1)
        array_pred = (test_images @ programmed.T).argmax(axis=1)
        sw_score = float(np.mean(sw_pred == test_labels))
        array_score = float(np.mean(array_pred == test_labels))
        history.append((epoch, sw_score, array_score))
        print(f"Epoch {epoch:2d}: software {sw_score:.2%}, FE-PS {array_score:.2%}", flush=True)
    confusion = np.bincount(10 * test_labels + array_pred, minlength=100).reshape(10, 10)
    return history, software, target_v, states, confusion


def plot_results(history, confusion, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter

    fig, (line, matrix) = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    epochs, software, simulated = np.array(history).T
    line.plot(epochs, software, "o-", ms=3, color="#155F86", label="Continuous software weights")
    line.plot(epochs, simulated, "s-", ms=3, color="#BC5026", label="16-state FE-PS simulation")
    line.set(title="Fashion-MNIST test accuracy", xlabel="Epoch", ylabel="Accuracy")
    line.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    line.yaxis.set_major_locator(MultipleLocator(0.05))
    line.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    line.grid(axis="y", alpha=0.22)
    line.spines[["top", "right"]].set_visible(False)
    line.legend(loc="best", fontsize=9, frameon=False)
    matrix.imshow(confusion, vmin=0, vmax=1000, cmap="Blues")
    matrix.set(xticks=range(10), yticks=range(10), xlabel="Predicted class", ylabel="True class",
               title="FE-PS confusion matrix · final epoch")
    for i, j in np.ndindex(confusion.shape):
        value = confusion[i, j]
        matrix.text(j, i, str(value), ha="center", va="center", fontsize=8,
                    color="white" if value > 560 else "#163452")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(config, output):
    output = output.resolve()
    if output.exists() or output.is_relative_to((ROOT / "data").resolve()):
        raise ValueError("Choose a new output directory outside the raw data folder")
    with config.open("rb") as stream:
        settings = tomllib.load(stream)
    if not 0 <= settings["threshold"] <= 1:
        raise ValueError("threshold must lie in [0, 1]")
    if not np.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive and finite")
    for key in ("epochs", "batch_size"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")

    time_s, responsivity, offset, voltage = calibration()
    train = load_split(True, settings["threshold"])
    test = load_split(False, settings["threshold"])
    with threadpool_limits(limits=1, user_api="blas"):
        history, software, target_v, states, confusion = fit(settings, train, test, voltage)

    metadata = {
        "paper_doi": "10.1038/s41467-025-67103-x",
        "source_sheet": "Fig. 5f",
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "settings": settings,
        "input": "Fashion-MNIST, normalized pixel > threshold, same split and sample order for both models",
        "class_order": FashionMNIST.classes,
        "training": "SGD with softmax cross-entropy, no bias, shuffled per epoch, PCG64",
        "initialization": "Identical weights at the measured state nearest zero volts",
        "array_update": "Straight-through voltage gradient, bounded continuous target, nearest measured voltage after each batch",
        "readout": "Lit pixel contributes its measured Vph, dark pixel contributes zero. Sum over 784 pixels.",
        "read_time_s": time_s,
        "light_mw_cm2": CALIBRATION_LIGHT,
        "final_accuracy": {"software": history[-1][1], "feps": history[-1][2]},
        "peak_test_accuracy": {"software": max(row[1] for row in history), "feps": max(row[2] for row in history)},
        "state_counts": np.bincount(states.ravel(), minlength=17)[1:].tolist(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "torchvision": torchvision.__version__, "openpyxl": openpyxl.__version__},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".fashion-") as temp:
        staging = Path(temp) / output.name
        staging.mkdir()
        with (staging / "accuracy.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("epoch", "software_accuracy", "feps_accuracy"))
            writer.writerows(history)
        np.savez_compressed(staging / "model.npz", software=software, target_v=target_v,
                            state_ids=states, measured_v=voltage, responsivity=responsivity,
                            offset_v=offset, feps_confusion=confusion)
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        plot_results(history, confusion, staging / "recognition.png")
        staging.rename(output)


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.config, args.output)
