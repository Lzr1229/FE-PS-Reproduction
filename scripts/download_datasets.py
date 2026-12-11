"""Download and verify the official MNIST and Fashion-MNIST datasets."""

import gzip
import hashlib
import tempfile
from pathlib import Path

import torch
from torchvision import datasets


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
IMAGE_SIZE = (28, 28)
SPLITS = (("train", 60_000), ("test", 10_000))


class FashionMNIST(datasets.FashionMNIST):
    # Prefer the dataset publisher's HTTPS copy of the original archives.
    mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        *datasets.FashionMNIST.mirrors,
    ]


def verify_files(dataset_type, folder):
    raw = folder / "raw"
    for filename, expected_md5 in dataset_type.resources:
        archive = raw / filename
        idx = archive.with_suffix("")
        if not archive.is_file() or not idx.is_file():
            raise FileNotFoundError(f"Expected both {archive} and {idx}")

        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != expected_md5:
                raise ValueError(f"Archive checksum mismatch: {archive}")
        with gzip.open(archive, "rb") as unpacked, idx.open("rb") as stream:
            expected_sha256 = hashlib.file_digest(unpacked, "sha256").hexdigest()
            actual_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(f"IDX payload differs from its official archive: {idx}")
        print(f"  {filename} MD5={expected_md5}; {idx.name} SHA256={actual_sha256}")


def verify_split(dataset, split, expected_count):
    pixels, targets = dataset.data, dataset.targets
    if len(dataset) != expected_count or pixels.shape != (expected_count, *IMAGE_SIZE):
        raise ValueError(f"{split}: unexpected image count or shape {tuple(pixels.shape)}")
    if pixels.dtype != torch.uint8:
        raise ValueError(f"{split}: unexpected pixel dtype {pixels.dtype}")
    if targets.shape != (expected_count,) or targets.dtype != torch.int64:
        raise ValueError(f"{split}: unexpected target count, shape or dtype")
    if targets.unique().tolist() != list(range(10)):
        raise ValueError(f"{split}: expected all 10 labels from 0 to 9")

    image, label = dataset[0]
    if image.mode != "L" or image.size != IMAGE_SIZE or label != int(targets[0]):
        raise ValueError(f"{split}: invalid grayscale sample")
    low, high = torch.aminmax(pixels)
    label_counts = torch.bincount(targets).tolist()
    print(
        f"  {split}: images={len(dataset)}, size={image.size}, "
        f"pixels={pixels.dtype} [{low.item()}, {high.item()}], "
        f"labels={targets.numel()} ({targets.dtype}), label_counts={label_counts}, "
        f"sample[0]={label} ({dataset.classes[label]})"
    )


def verify_dataset(dataset_type, root, training_set=None):
    folder = root / dataset_type.__name__
    verify_files(dataset_type, folder)
    # Torchvision prioritizes the legacy cache when both legacy split files exist.
    processed = folder / "processed"
    if all((processed / name).is_file() for name in ("training.pt", "test.pt")):
        raise ValueError(f"Legacy cached splits in {processed} take precedence over the raw files")

    for split, count in SPLITS:
        if split == "train" and training_set is not None:
            dataset = training_set
        else:
            dataset = dataset_type(root=root, train=split == "train", download=False)
        verify_split(dataset, split, count)


def prepare_dataset(dataset_type):
    name = dataset_type.__name__
    target = DATA_ROOT / name
    if target.exists() or target.is_symlink():
        print(f"{name}: verifying existing files in {target}", flush=True)
        verify_dataset(dataset_type, DATA_ROOT)
        return

    # Publish the dataset folder only after both splits pass validation.
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=DATA_ROOT) as staging:
        staging_root = Path(staging)
        print(f"{name}: downloading into a staging folder", flush=True)
        training_set = dataset_type(root=staging_root, train=True, download=True)
        verify_dataset(dataset_type, staging_root, training_set)
        (staging_root / name).rename(target)
    print(f"{name}: installed in {target}", flush=True)


def main():
    DATA_ROOT.mkdir(exist_ok=True)
    failures = []
    for dataset_type in (datasets.MNIST, FashionMNIST):
        try:
            prepare_dataset(dataset_type)
        except (OSError, RuntimeError, ValueError, EOFError) as error:
            failures.append(f"{dataset_type.__name__}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
