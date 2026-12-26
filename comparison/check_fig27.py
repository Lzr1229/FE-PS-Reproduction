"""Read Supplementary Fig. 27, compare printed vs noise-ranked halves.

Run from program/ with a NEW output directory. No source images are written.
"""
import argparse
import csv
import hashlib
import math
import re
import sys
import tomllib
from pathlib import Path

import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import letter_recognition as letters

PDF = ROOT / "41467_2025_67103_MOESM1_ESM.pdf"
BASE = ROOT / "comparison/noise.csv"
CONFIG = tomllib.loads(letters.DEFAULT_CONFIG.read_text(encoding="utf8"))
# Fixed XObject IDs for the exact file below. Each group has 4 strips of
# 50 letters. The PDF stores U first, then S, C, N. Read by visual position.
LEFT = (359, 363, 381, 385, 389)
RIGHT = (367, 371, 393, 397, 401)
ORDER = (1, 2, 3, 0)
SIGMAS = CONFIG["noise_std"][1:]
LABEL = np.repeat(np.arange(4), 100)
TRUTH = letters.PATTERNS[:, None, :]


def verify():
    for path, expected in [
        (PDF, "9de0fefbe70124193c3069ab43aea4e1895bc47a7417de3adfa7f463aec11d98"),
        (letters.SOURCE, "16f16ab216fa1f9986fbcc1074784febe119c0c9d389a44e791239ba0c099009"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Recheck PDF layout or measurement table: {path.name}")


def extract():
    pdf = PdfReader(PDF)
    strips = {}
    for page in (33, 34):
        for item in pdf.pages[page].images:
            image = np.asarray(item.image)
            if image.shape in ((1422, 35, 3), (32, 35, 3)):
                strips[int(Path(item.name).stem.removeprefix("Image"))] = image
    # Purple is 1, white is 0. Green spans 0..255. Avoid the cell borders.
    cols = np.array([9, 17, 25])
    rows = np.rint(np.arange(50)[:, None]*28.32 + [9.5, 17.5, 25.5]).astype(int)

    def group(start, count):
        # The four clean glyphs are separate, shorter images.
        y = np.array([[9, 16, 24]]) if count == 1 else rows
        def read(dy, dx):
            return np.stack([
                255 - strips[start+k][y[:, :, None]+dy, cols+dx, 1]
                for k in ORDER
            ]).reshape(4, count, 9)
        center = read(0, 0)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                np.testing.assert_array_equal(center, read(dy, dx))
        return center.astype(float) / 255

    np.testing.assert_array_equal(group(355, 1), TRUTH)
    return {i: group(i, 50) for i in LEFT + RIGHT}


def ranked(groups, ids, rows=slice(None), power=2):
    # Neither the model nor Fig. 28 enters the assignment.
    def moment(i):
        return np.mean(np.abs(groups[i][:, rows] - TRUTH)**power)
    return tuple(sorted(ids, key=moment))


def figure28_counts():
    """Digitize vector coordinates AFTER grouping. Counts are inferred, not logs."""
    shape = PdfReader(PDF).pages[37]
    for _ in range(3):
        shape = next(iter(shape["/Resources"]["/XObject"].values())).get_object()
    stream = shape.get_data().decode("latin1").replace("\r", "")
    blue, red = stream.split("0 0 1 RG", 1)[1].split("1 0 0 RG", 1)
    ideal = re.findall(r"[\d.]+ ([\d.]+) m\s+[\d.]+ [\d.]+ [\d.]+ [\d.]+ [\d.]+ [\d.]+ c", blue)
    hardware = re.findall(r"[\d.]+ ([\d.]+) [ml]\b", red.split("1 0 0 rg")[0])
    assert len(ideal) == len(hardware) == 6
    # 70% and 100% major ticks. 400 examples only for the five noisy conditions.
    assert "992.55 907.97 m" in stream and "992.55 2730.5 m" in stream
    def counts(values):
        raw = 280 + (np.array(values[1:], float)-907.97)*120/(2730.5-907.97)
        assert np.max(np.abs(raw - np.rint(raw))) < .1
        return np.rint(raw).astype(int)
    return counts(ideal), counts(hardware)


def bounds(x, w, transform, tol):
    # For each rival, minimize/maximize the true-minus-rival score.
    # Counts are conservative outer bounds, not confidence intervals.
    delta = w[LABEL, None, :] - w[None, :, :]
    lo, hi = [transform(np.clip(x + d, 0, 1))[:, None, :] for d in (-tol, tol)]
    margin = np.minimum(delta*lo, delta*hi).sum(2)
    ceiling = np.maximum(delta*lo, delta*hi).sum(2)
    margin[np.arange(len(x)), LABEL] = np.inf
    return int((margin.min(1) > 1e-9).sum()), int((ceiling.min(1) >= -1e-9).sum())


def percent(x, w):
    # Prevent floating point addition order from breaking ties.
    scores = np.round(x @ w.T, 10)
    return 100 * np.count_nonzero(scores.argmax(1) == LABEL) / len(LABEL)


def save(folder, name, header, rows):
    with (folder / name).open("x", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def main(folder):
    verify()
    groups = extract()
    left, right = [ranked(groups, ids) for ids in (LEFT, RIGHT)]
    for ids, order in [(LEFT, left), (RIGHT, right)]:
        for part in (slice(None, None, 2), slice(1, None, 2), slice(None)):
            for power in (1, 2):
                if ranked(groups, ids, part, power) != order:
                    raise ValueError("Half-panel order unstable, inspect before grouping")
    print("Ranked L/R:", left, right)
    halves = []
    for side, ids, order in [('L', LEFT, left), ('R', RIGHT, right)]:
        for printed, i in zip(SIGMAS, ids):
            e = abs(groups[i] - TRUTH)
            halves.append([side, printed, i, round(e.mean(), 6),
                           round(np.sqrt((e**2).mean()), 6), SIGMAS[order.index(i)]])
    weights, expected, _ = letters.read_reference()
    signs = np.sign(weights)

    def voltage(x):
        return letters.array_voltages(x, np.eye(9), CONFIG)

    np.testing.assert_allclose(voltage(letters.PATTERNS) @ signs.T, expected, atol=1e-10)
    baseline = np.loadtxt(BASE, delimiter=",", skiprows=1)
    assert baseline.shape == (5000, 4)
    results, controls = [], []
    for mode, pairs in [('printed', zip(LEFT, RIGHT)), ('ranked', zip(left, right))]:
        for sigma, (a, b) in zip(SIGMAS, pairs):
            x = np.concatenate([groups[a], groups[b]], axis=1).reshape(400, 9)
            for variant, fn in [('linear', lambda z: z), ('array', voltage)]:
                z = fn(x)
                results.append([mode, sigma, a, b, variant, percent(z, signs),
                                *bounds(x, signs, fn, 0), *bounds(x, signs, fn, 1/255)])
            if mode == 'ranked':
                # Preserve each letter's nine individual pixel distributions,
                # but randomly break the association of pixels within images.
                rng = np.random.default_rng(42)
                cube = x.reshape(4, 100, 9)
                shuffled = [percent(voltage(rng.permuted(cube, axis=1).reshape(400, 9)), signs)
                            for _ in range(1000)]
                all_changed = (np.abs(x-letters.PATTERNS[LABEL]) > .01).all(1)
                base = baseline[baseline[:, 1] == sigma, 3]
                assert len(base) == 1000
                controls.append([sigma, round(float(base.mean()), 6),
                                 round(float(np.mean(shuffled)), 6), percent(voltage(x), signs),
                                 int(all_changed.sum())])
    ideal, hardware = figure28_counts()
    comparisons = []
    for j, sigma in enumerate(SIGMAS):
        for model, target in [('linear', ideal[j]), ('array', hardware[j])]:
            printed, ranked_pct = [r[5] for r in results if r[1] == sigma and r[4] == model]
            comparisons.append([sigma, model, target, target/4, printed, ranked_pct,
                                int(4*ranked_pct-target)])
    folder.mkdir(parents=True, exist_ok=False)
    save(folder, "halves.csv", "side printed_sigma first_id mae rms rank_sigma", halves)
    save(folder, "replay.csv",
         "group sigma left_id right_id model pct strict_correct possible_with_ties min_1level max_1level",
         results)
    save(folder, "controls.csv",
         "sigma iid_mean_pct shuffled_mean_pct ranked_pct changed_all_9_gt_0.01", controls)
    save(folder, "comparison.csv",
         "sigma model inferred_fig28_count fig28_pct printed_pct ranked_pct delta_count",
         comparisons)
    print("IID expected count for all 9 changes > 0.01:",
          [round(400*(.5*math.erfc(.01/(s*math.sqrt(2))))**9, 3) for s in SIGMAS])
    print(*controls, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new output folder")
    main(parser.parse_args().folder)
