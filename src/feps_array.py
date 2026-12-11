"""Simulate the 28 × 28 MNIST FE-PS array using measured Figure 3g pulse peaks."""

import argparse
import csv
import hashlib
import json
import platform
import re
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openpyxl
import scipy
from openpyxl.utils.cell import get_column_letter
from scipy.signal import find_peaks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "mnist_feps_array.toml"
DEFAULT_SOURCE = PROJECT_ROOT / "41467_2025_67103_MOESM5_ESM.xlsx"
DEFAULT_INPUT = PROJECT_ROOT / "results" / "processed_data" / "mnist" / "test.npz"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "mnist_feps_array"
TRACE_HEADER = re.compile(r"State (I{1,3})_Vph \(V\)_Ilight = (\d+) mW/cm2")
MIN_PEAK_SEPARATION_SAMPLES = 3


@dataclass(frozen=True)
class Peak:
    time_s: float | None
    voltage_v: float
    source_cells: str = ""


DARK_PEAK = Peak(time_s=None, voltage_v=0.0)


def load_settings(path: Path) -> dict:
    with path.open("rb") as stream:
        settings = tomllib.load(stream)

    levels = np.asarray(settings["pixel_values"], dtype=np.float32)
    irradiance = np.asarray(settings["irradiance_mw_cm2"])
    if (
        levels.ndim != 1 or levels.size < 2 or levels[0] != 0 or levels[-1] > 1
        or not np.all(np.diff(levels) > 0)
    ):
        raise ValueError("pixel_values must be increasing brightness levels in [0, 1], starting at 0")
    if (
        irradiance.shape != levels.shape or irradiance.dtype.kind not in "iu"
        or irradiance[0] != 0 or not np.all(np.diff(irradiance) > 0)
    ):
        raise ValueError("irradiance_mw_cm2 must provide increasing integer levels, starting at 0")
    for name in ("threshold_v", "min_peak_prominence_v"):
        value = settings[name]
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number")

    conditions = settings["pulses_by_state"]
    if not conditions or not set(conditions).issubset({"I", "II", "III"}):
        raise ValueError("pulses_by_state must specify one or more of I, II and III")
    for state, pulses in conditions.items():
        if not pulses or any(type(n) is not int or n < 1 for n in pulses) or len(pulses) != len(set(pulses)):
            raise ValueError(f"State {state} requires distinct positive integer pulse counts")
    return settings


def measure_peaks(rows: list, col: int, count: int, prominence_v: float) -> list[Peak]:
    """Extract chronological local maxima from one time/voltage column pair."""
    points = [
        (row_number, float(row[col - 1]), float(row[col]))
        for row_number, row in enumerate(rows, start=2)
        if row[col - 1] is not None and row[col] is not None
    ]
    source_rows, times, volts = np.asarray(points, dtype=np.float64).T
    if not np.all(np.isfinite(volts)) or not np.all(np.diff(times) > 0):
        raise ValueError("Expected finite voltages and strictly increasing sample times")

    indices, _ = find_peaks(volts, prominence=prominence_v, distance=MIN_PEAK_SEPARATION_SAMPLES)
    indices = indices[:count]
    spacing_s = np.diff(times[indices])
    if len(indices) != count or not np.all((spacing_s >= 4.0) & (spacing_s <= 8.0)):
        raise ValueError("Measured peaks do not resolve the requested pulse sequence")

    time_col, voltage_col = get_column_letter(col), get_column_letter(col + 1)
    result = []
    for index in indices:
        row = int(source_rows[index])
        result.append(Peak(float(times[index]), float(volts[index]), f"{time_col}{row}:{voltage_col}{row}"))
    return result


def read_figure_3g(path: Path, settings: dict) -> dict[tuple[str, int], list[Peak]]:
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        header, *rows = book[settings["source_sheet"]].values
    finally:
        book.close()

    conditions = settings["pulses_by_state"]
    irradiance = settings["irradiance_mw_cm2"][1:]
    curves = {}
    for col, value in enumerate(header):
        match = TRACE_HEADER.fullmatch(str(value))
        if match is None:
            continue
        state, intensity_text = match.groups()
        intensity = int(intensity_text)
        if state in conditions and intensity in irradiance:
            try:
                curves[state, intensity] = measure_peaks(
                    rows, col, max(conditions[state]), settings["min_peak_prominence_v"]
                )
            except ValueError as error:
                raise ValueError(f"State {state}, {intensity} mW/cm2: {error}") from error

    missing = {(state, intensity) for state in conditions for intensity in irradiance} - curves.keys()
    if missing:
        raise ValueError(f"Missing Figure 3g traces: {sorted(missing)}")
    return curves


def simulate(images: np.ndarray, settings: dict, curves: dict) -> tuple[dict, list, dict]:
    levels = np.asarray(settings["pixel_values"], dtype=np.float32)
    if not np.all(np.isin(np.unique(images), levels)):
        raise ValueError("Input images contain brightness levels outside the configured levels")
    image_levels = np.searchsorted(levels, images).astype(np.uint8)
    level_counts = np.bincount(image_levels.ravel(), minlength=len(levels))
    threshold = settings["threshold_v"]
    irradiance = settings["irradiance_mw_cm2"]

    outputs, response_rows, stats = {}, [], {}
    for state, counts in settings["pulses_by_state"].items():
        for count in counts:
            peaks = [DARK_PEAK] + [curves[state, intensity][count - 1] for intensity in irradiance[1:]]
            binary = (np.array([peak.voltage_v for peak in peaks]) > threshold).astype(np.uint8)
            name = f"state_{state}_pulses_{count}"
            outputs[name] = binary[image_levels]
            stats[name] = {
                "foreground_retained_pixels": int(level_counts[1:] @ binary[1:]),
                "foreground_input_pixels": int(level_counts[1:].sum()),
                "background_output_one_pixels": int(level_counts[0] * binary[0]),
            }
            for level, intensity, peak, flag in zip(settings["pixel_values"], irradiance, peaks, binary):
                response_rows.append((
                    state, count, level, intensity, peak.time_s, peak.voltage_v, int(flag), peak.source_cells
                ))
    return outputs, response_rows, stats


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(settings: dict, source: Path, input_file: Path, output: Path) -> None:
    output = output.resolve()
    if output.is_relative_to((PROJECT_ROOT / "data").resolve()):
        raise ValueError("The output directory must be outside the raw data directory")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output directory.")

    with np.load(input_file, allow_pickle=False) as prepared:
        images, labels = prepared["images"], prepared["labels"]
    if images.ndim != 3 or images.shape[1:] != (28, 28) or len(images) == 0:
        raise ValueError(f"Expected nonempty input images of shape (N, 28, 28), got {images.shape}")
    if labels.shape != (len(images),) or labels.dtype.kind not in "iu":
        raise ValueError("Expected one integer label per input image")

    curves = read_figure_3g(source, settings)
    outputs, rows, stats = simulate(images, settings, curves)
    metadata = {
        "dataset": "MNIST test",
        "input_shape": list(images.shape),
        "paper_doi": "10.1038/s41467-025-67103-x",
        "source_file": source.name,
        "source_sha256": sha256_file(source),
        "input_file": input_file.name,
        "input_sha256": sha256_file(input_file),
        "paper_simulation_protocol": {"capacitance_pf": 100, "pulse_width_s": 2.5, "pulse_interval_s": 3.0},
        "settings": settings,
        "readout": {
            "model": "Figure 3g measured local maximum at the requested pulse",
            "comparator": "Vph > threshold_v",
            "dark_voltage_v": DARK_PEAK.voltage_v,
            "min_peak_separation_samples": MIN_PEAK_SEPARATION_SAMPLES,
            "pulse_spacing_validation_s": [4.0, 8.0],
        },
        "pixel_counts_by_condition": stats,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "openpyxl": openpyxl.__version__,
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp_dir:
        staging = Path(temp_dir) / output.name
        staging.mkdir()
        np.savez_compressed(staging / "images.npz", labels=labels, **outputs)
        with (staging / "response.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "state", "pulses", "pixel_value", "irradiance_mw_cm2",
                "peak_time_s", "photovoltage_v", "binary_output", "source_cells"
            ))
            writer.writerows(rows)
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)

    print(f"Saved {len(images):,} binary images for each of {len(outputs)} FE-PS conditions to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="TOML array settings")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Paper source-data workbook")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Randomized MNIST test NPZ")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New output directory")
    args = parser.parse_args()
    try:
        prepare(load_settings(args.config), args.source, args.input, args.output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

