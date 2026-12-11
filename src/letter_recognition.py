"""Independent 4 x 9 letter training, FE-PS readout and Gaussian-noise test."""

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
from scipy.special import softmax


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "41467_2025_67103_MOESM5_ESM.xlsx"
DEFAULT_CONFIG = ROOT / "configs" / "letter_recognition.toml"
DEFAULT_OUTPUT = ROOT / "results" / "letter_recognition"
LETTERS = ("S", "C", "N", "U")
# Figure 6d, row-major order. Only the four noise-free images enter training.
PATTERNS = np.array([
    [[0, 1, 1], [1, 1, 1], [1, 1, 0]],
    [[1, 1, 1], [1, 0, 0], [1, 1, 1]],
    [[1, 0, 1], [1, 1, 1], [1, 0, 1]],
    [[1, 0, 1], [1, 0, 1], [1, 1, 1]],
], dtype=np.float64).reshape(4, 9)


def train(settings):
    """Full-batch SGD for the four-class softmax cross-entropy."""
    weights = np.zeros((4, 9))
    targets = np.eye(4)
    history = []
    for epoch in range(settings["epochs"] + 1):
        probabilities = softmax(PATTERNS @ weights.T, axis=1)
        loss = -np.log(probabilities.diagonal()).mean()
        accuracy = np.mean(probabilities.argmax(axis=1) == np.arange(4))
        history.append((epoch, float(loss), float(accuracy)))
        if epoch < settings["epochs"]:
            gradient = (probabilities - targets).T @ PATTERNS / len(PATTERNS)
            weights -= settings["learning_rate"] * gradient
    return weights, history


def array_voltages(images, signs, settings):
    # The published affine relation applies over 20–70 mW/cm².
    # Interpolate its offset from zero in darkness to the measured range.
    light = images * settings["full_light_mw_cm2"]
    offset = settings["offset_v"] * np.clip(light / 20.0, 0.0, 1.0)
    pixel_voltage = settings["responsivity"] * light + offset
    return pixel_voltage @ signs.T


def read_reference():
    book = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    try:
        expected_pixels = np.array([
            [book["Fig. 6e"].cell(row, col).value
             for row in range(2, 5) for col in range(first, first + 3)]
            for first in (1, 5, 9, 13)
        ], dtype=float)
        measured = np.array(list(book["Fig. 6h"].iter_rows(
            min_row=2, max_row=5, min_col=2, max_col=5, values_only=True)), dtype=float)
        expected = np.array(list(book["Fig. 6h"].iter_rows(
            min_row=9, max_row=12, min_col=2, max_col=5, values_only=True)), dtype=float)
    finally:
        book.close()
    if not np.allclose(PATTERNS @ expected_pixels.T, expected, atol=1e-10, rtol=0):
        raise ValueError("Figure 6d pattern order is inconsistent with Figures 6e and 6h")
    return expected_pixels, expected, measured


def evaluate_noise(weights, signs, settings):
    rng = np.random.default_rng(settings["seed"])
    scores = []
    confusion = []
    for sigma in settings["noise_std"]:
        repeats = settings["samples_per_letter"] if sigma else 1
        labels = np.repeat(np.arange(4), repeats)
        inputs = PATTERNS[labels]
        if sigma:
            noise = rng.normal(0, sigma, size=inputs.shape)
            inputs = np.clip(inputs + noise, 0, 1)
        logits = (inputs @ weights.T, array_voltages(inputs, signs, settings))
        correct, matrices = [], []
        for values in logits:
            prediction = softmax(values, axis=1).argmax(axis=1)
            correct.append(int(np.count_nonzero(prediction == labels)))
            matrices.append(np.bincount(4 * labels + prediction, minlength=16).reshape(4, 4))
        scores.append((sigma, len(labels), *correct, *(n / len(labels) for n in correct)))
        confusion.append(matrices)
    return scores, np.asarray(confusion)


def plot_results(history, scores, replay, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    epochs, loss, _ = np.array(history).T
    axes[0].plot(epochs, loss, color="#135D88", marker=".", linewidth=2)
    axes[0].set(title="Software training on S, C, N, U", xlabel="Epoch", ylabel="Cross-entropy loss")
    sigma, _, _, _, software, array = np.array(scores).T
    axes[1].plot(sigma, software, "o--", color="#135D88", label="Continuous software weights")
    axes[1].plot(sigma, array, "s-", color="#BB4C25", label="Binary FE-PS simulation")
    axes[1].plot(sigma, np.array(replay)[:, -1], "^:", color="#446B48", label="Fig. 6e weight replay")
    axes[1].set(title="Recognition under Gaussian noise", xlabel="Noise standard deviation",
                ylabel="Accuracy", ylim=(0.6, 1.025))
    axes[1].set_yticks(np.arange(0.6, 1.01, 0.1))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].legend(fontsize=8, loc="lower left", frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def run(config, output):
    with config.open("rb") as stream:
        settings = tomllib.load(stream)
    output = output.resolve()
    if output.exists() or output.is_relative_to((ROOT / "data").resolve()):
        raise ValueError("Choose a new output directory outside the raw data folder")
    if settings["epochs"] < 1 or settings["samples_per_letter"] < 1 or settings["learning_rate"] <= 0:
        raise ValueError("Training and sample counts and learning rate must be positive")
    if not 0 < settings["full_light_mw_cm2"] <= 70:
        raise ValueError("Full-light intensity must lie in (0, 70] mW/cm²")
    weights, history = train(settings)
    signs = np.where(weights > settings["weight_threshold"], 1, -1)
    clean = array_voltages(PATTERNS, signs, settings)
    scores, matrices = evaluate_noise(weights, signs, settings)

    # Published data are read only after independent training and evaluation.
    reference, expected, measured = read_reference()
    replay, _ = evaluate_noise(weights, np.sign(reference), settings)
    disagreements = np.argwhere(signs != np.sign(reference))
    metadata = {
        "paper_doi": "10.1038/s41467-025-67103-x",
        "settings": settings,
        "letters": LETTERS,
        "training": "Zero initialization, no bias, full-batch SGD and cross-entropy",
        "noise": "Independent Gaussian noise per pixel, clipped to [0, 1], NumPy PCG64",
        "readout": "Sum signed photovoltages, softmax, then argmax. Linear interpolation from dark to 20 mW/cm².",
        "confusion_axes": ["noise level", "software then FE-PS", "true class", "predicted class"],
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "different_signs_from_figure_6e": [
            {"letter": LETTERS[row], "pixel_row": int(col // 3 + 1), "pixel_column": int(col % 3 + 1)}
            for row, col in disagreements
        ],
        "clean_predicted_letters": [LETTERS[i] for i in clean.argmax(axis=1)],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "openpyxl": openpyxl.__version__},
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".letters-") as temp:
        staging = Path(temp) / output.name
        staging.mkdir()
        for name, headers, rows in (
            ("training.csv", ("epoch", "loss", "accuracy"), history),
            ("noise.csv", ("sigma", "samples", "software_correct", "feps_correct",
                           "software_accuracy", "feps_accuracy", "figure_6e_replay_accuracy"),
             [(*row, ref[-1]) for row, ref in zip(scores, replay)]),
        ):
            with (staging / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(headers)
                writer.writerows(rows)
        with (staging / "voltages.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("input", "output_neuron", "independent_v", "paper_expected_v", "paper_measured_v"))
            for i, letter in enumerate(LETTERS):
                for j, neuron in enumerate(LETTERS):
                    writer.writerow((letter, neuron, round(clean[i, j], 10), expected[i, j], measured[i, j]))
        np.savez_compressed(staging / "model.npz", patterns=PATTERNS, weights=weights,
                            binary_weights=signs, confusion=matrices)
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        plot_results(history, scores, replay, staging / "recognition.png")
        staging.rename(output)
    print("Clean predictions:", metadata["clean_predicted_letters"])
    print("Differences from Fig. 6e:", metadata["different_signs_from_figure_6e"])
    for row in scores:
        print(f"sigma {row[0]:.1f}: software {row[-2]:.2%}, simulated FE-PS {row[-1]:.2%}")


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.config, args.output)
