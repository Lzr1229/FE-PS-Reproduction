"""Reproduce the shared MNIST software readout used for FE-PS visual adaptation."""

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
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DATA = PROJECT_ROOT / "results" / "processed_data" / "mnist"
ARRAY_RESULTS = PROJECT_ROOT / "results" / "mnist_feps_array"
SOURCE_BOOK = PROJECT_ROOT / "41467_2025_67103_MOESM5_ESM.xlsx"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "mnist_recognition.toml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "mnist_recognition"
CONDITIONS = (
    "randomized_input",
    "state_I_pulses_1",
    "state_I_pulses_3",
    "state_I_pulses_6",
    "state_II_pulses_6",
    "state_III_pulses_6",
)
FIGURE_PANELS = (
    ("Fig. 4e", "State I · pulse count", (0, 1, 2, 3), ("Randomized input", "1 pulse", "3 pulses", "6 pulses")),
    ("Fig. 4f", "Six pulses · polarization state", (0, 3, 4, 5), ("Randomized input", "State I", "State II", "State III")),
)


def load_settings(path: Path) -> dict:
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    for name in ("seed", "batch_size", "updates", "evaluate_every"):
        value = settings[name]
        minimum = 0 if name == "seed" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    learning_rate = settings["learning_rate"]
    if type(learning_rate) not in (float, int) or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a finite positive number")
    return settings


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    train_path = PREPARED_DATA / "train.npz"
    test_path = PREPARED_DATA / "test.npz"
    array_path = ARRAY_RESULTS / "images.npz"
    hashes = {
        "mnist_train": sha256_file(train_path),
        "mnist_test_randomized": sha256_file(test_path),
        "mnist_test_feps_outputs": sha256_file(array_path),
    }
    provenance = json.loads((ARRAY_RESULTS / "metadata.json").read_text(encoding="utf-8"))
    if provenance["input_sha256"] != hashes["mnist_test_randomized"]:
        raise ValueError("The FE-PS output was generated from a different randomized test input")

    with (
        np.load(train_path, allow_pickle=False) as train,
        np.load(test_path, allow_pickle=False) as test,
        np.load(array_path, allow_pickle=False) as array,
    ):
        train_images, train_labels = train["images"], train["labels"]
        test_labels = test["labels"]
        if not np.array_equal(test_labels, array["labels"]):
            raise ValueError("Randomized and FE-PS test labels must match in order")
        evaluation_images = [test["images"], *(array[name] for name in CONDITIONS[1:])]

    if train_images.shape != (60_000, 28, 28) or train_images.dtype != np.float32:
        raise ValueError("Expected 60,000 normalized float32 MNIST training images")
    if not np.all((train_images >= 0) & (train_images <= 1)):
        raise ValueError("Training pixels must be in [0, 1]")
    for name, images in zip(CONDITIONS, evaluation_images):
        if images.shape != (10_000, 28, 28):
            raise ValueError(f"{name}: expected 10,000 test images of size 28 × 28")
        if name == "randomized_input":
            if images.dtype != np.float32 or not np.all((images >= 0) & (images <= 1)):
                raise ValueError("Expected randomized float32 test inputs in [0, 1]")
        elif images.dtype != np.uint8 or np.any(images > 1):
            raise ValueError(f"{name}: expected binary uint8 FE-PS outputs")
    for labels, size in ((train_labels, 60_000), (test_labels, 10_000)):
        if labels.shape != (size,) or labels.dtype != np.int64 or not np.all((labels >= 0) & (labels <= 9)):
            raise ValueError("MNIST labels must be aligned int64 digits from 0 to 9")

    return (
        torch.from_numpy(train_images).flatten(1),
        torch.from_numpy(train_labels),
        torch.from_numpy(np.stack(evaluation_images, dtype=np.float32)).flatten(2),
        torch.from_numpy(test_labels),
        hashes,
    )


def accuracy(model: nn.Linear, images: torch.Tensor, labels: torch.Tensor) -> list[float]:
    with torch.inference_mode():
        predictions = model(images).argmax(dim=-1)
        correct = (predictions == labels).sum(dim=-1)
    return [count / labels.numel() for count in correct.tolist()]


def train_readout(
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    evaluation_images: torch.Tensor,
    evaluation_labels: torch.Tensor,
    settings: dict,
) -> tuple[nn.Linear, list]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(settings["seed"])
    batches_rng = torch.Generator(device="cpu").manual_seed(settings["seed"])

    model = nn.Linear(784, 10, bias=True, device="cpu")
    optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    batch_size = settings["batch_size"]
    updates = settings["updates"]
    batches_per_epoch = (len(train_images) + batch_size - 1) // batch_size
    history = [(0, None, *accuracy(model, evaluation_images, evaluation_labels))]

    for step in range(1, updates + 1):
        start = ((step - 1) % batches_per_epoch) * batch_size
        if start == 0:
            order = torch.randperm(len(train_images), generator=batches_rng)
        batch = order[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(train_images[batch]), train_labels[batch])
        loss.backward()
        optimizer.step()

        if step % settings["evaluate_every"] == 0 or step == updates:
            history.append((step, loss.item(), *accuracy(model, evaluation_images, evaluation_labels)))
    return model, history


def read_published_curves() -> dict[str, np.ndarray]:
    workbook = openpyxl.load_workbook(SOURCE_BOOK, read_only=True, data_only=True)
    try:
        curves = {}
        for sheet, *_ in FIGURE_PANELS:
            rows = workbook[sheet].iter_rows(min_row=2, max_col=5, values_only=True)
            curve = np.asarray([row for row in rows if row[0] is not None], dtype=np.float64)
            if curve.ndim != 2 or curve.shape[1] != 5 or not np.all(np.isfinite(curve)):
                raise ValueError(f"Unexpected published accuracy data in {sheet}")
            if not np.all(np.diff(curve[:, 0]) > 0) or not np.all((curve[:, 1:] >= 0) & (curve[:, 1:] <= 1)):
                raise ValueError(f"Invalid published batches or accuracies in {sheet}")
            curves[sheet] = curve
    finally:
        workbook.close()
    return curves


def plot_accuracy(history: list, published: dict, destination: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    observed = np.asarray([(row[0], *row[2:]) for row in history])
    figure, panels = plt.subplots(1, 2, figsize=(10.4, 4.8), sharey=True)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.23, wspace=0.10)
    figure.suptitle("MNIST recognition with FE-PS preprocessing", x=0.08, ha="left",
                    fontsize=15, fontweight="bold")

    colors = ("#4a5263", "#c24f1c", "#267caa", "#0b7259", "#267caa", "#91527f")
    for axis, (sheet, title, condition_indices, labels) in zip(panels, FIGURE_PANELS):
        reference = published[sheet]
        for col, (index, label) in enumerate(zip(condition_indices, labels), start=1):
            color = colors[index]
            axis.plot(reference[:, 0], reference[:, col], color=color, linestyle="--", alpha=0.55, linewidth=1.2)
            axis.plot(observed[:, 0], observed[:, index + 1], color=color, label=label, linewidth=1.65)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("SGD updates / published batch")
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.legend(loc="lower right", fontsize=8, frameon=True)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    panels[0].set_ylabel("Test accuracy")
    figure.legend(
        handles=[
            Line2D([], [], color="#4a5263", label="Independent reproduction"),
            Line2D([], [], color="#4a5263", linestyle="--", alpha=0.55, label="Published Figure 4e / 4f"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=2, frameon=False, fontsize=9,
    )
    figure.savefig(destination, dpi=165, facecolor="white")
    plt.close(figure)


def run(settings: dict, output: Path) -> None:
    output = output.resolve()
    if output.is_relative_to((PROJECT_ROOT / "data").resolve()):
        raise ValueError("The output directory must be outside the raw data directory")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output directory.")

    train_images, train_labels, evaluation_images, evaluation_labels, hashes = load_inputs()
    published = read_published_curves()
    model, history = train_readout(train_images, train_labels, evaluation_images, evaluation_labels, settings)
    final_accuracy = dict(zip(CONDITIONS, history[-1][2:]))
    reference = {}
    for sheet, _, indices, _ in FIGURE_PANELS:
        last = published[sheet][-1]
        reference[sheet] = {
            "batch": int(last[0]),
            "accuracy": {CONDITIONS[index]: value for index, value in zip(indices, last[1:].tolist())},
        }
    batch_size = settings["batch_size"]
    batches_per_epoch = (len(train_labels) + batch_size - 1) // batch_size
    full_epochs, remaining_updates = divmod(settings["updates"], batches_per_epoch)
    examples_seen = full_epochs * len(train_labels) + min(len(train_labels), batch_size * remaining_updates)
    metadata = {
        "experiment": "MNIST recognition following empirical FE-PS array preprocessing",
        "paper_doi": "10.1038/s41467-025-67103-x",
        "model": "784-to-10 affine classifier, one checkpoint shared across all test inputs",
        "training": "CPU, normalized MNIST train, seeded shuffle without replacement, SGD, cross-entropy on logits",
        "initialization": "PyTorch Linear default weights and bias with the configured seed",
        "settings": settings,
        "train_split_size": len(train_labels),
        "training_examples_seen": examples_seen,
        "test_split_size": len(evaluation_labels),
        "input_sha256": hashes,
        "published_source": {"workbook": SOURCE_BOOK.name, "sha256": sha256_file(SOURCE_BOOK), "last_points": reference},
        "final_accuracy": final_accuracy,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
            "openpyxl": openpyxl.__version__,
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp_dir:
        staging = Path(temp_dir) / output.name
        staging.mkdir()
        with (staging / "accuracy.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("update", "last_batch_loss", *CONDITIONS))
            writer.writerows(history)
        np.savez_compressed(staging / "weights.npz", weight=model.weight.detach().numpy(), bias=model.bias.detach().numpy())
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        plot_accuracy(history, published, staging / "accuracy.png")
        staging.rename(output)

    for name, value in final_accuracy.items():
        print(f"{name}: {value:.2%}")
    print(f"Saved recognition experiment to {output}")


def main() -> None:
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="TOML training settings")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New output directory")
    args = parser.parse_args()
    try:
        run(load_settings(args.config), args.output)
    except (OSError, KeyError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

