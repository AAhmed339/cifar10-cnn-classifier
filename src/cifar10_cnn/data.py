"""Data loading with a leakage-free train / validation / test protocol.

* The 50,000 training images are split once, with a fixed seed, into
  45,000 for training and 5,000 for validation (model selection).
* The 10,000 official test images are used once, for the final report only.
* Augmentation (random crop + horizontal flip) is applied to the training
  subset only; validation and test images are just normalised.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

from . import MEAN, STD


def train_transform() -> T.Compose:
    return T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform() -> T.Compose:
    return T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


class ArrayDataset(Dataset):
    """Images stored as a uint8 array of shape (N, 32, 32, 3)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None) -> None:
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3) or images.dtype != np.uint8:
            raise ValueError("images must be a uint8 array of shape (N, 32, 32, 3)")
        if len(images) != len(labels):
            raise ValueError("images and labels must have the same length")
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform or eval_transform()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        from PIL import Image

        img = Image.fromarray(self.images[idx])
        return self.transform(img), int(self.labels[idx])


def _load_torchvision(root: Path, train: bool, download: bool):
    import torchvision

    ds = torchvision.datasets.CIFAR10(root=str(root), train=train, download=download)
    return np.asarray(ds.data, dtype=np.uint8), np.asarray(ds.targets, dtype=np.int64)


def _load_parquet(root: Path, train: bool):
    """Read the Hugging Face mirror (``uoft-cs/cifar10``) saved as parquet."""
    import pyarrow.parquet as pq
    from PIL import Image

    split = "train" if train else "test"
    files = sorted(root.glob(f"**/{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {split} parquet files under {root}")
    images, labels = [], []
    for f in files:
        table = pq.read_table(f).to_pydict()
        for img, label in zip(table["img"], table["label"]):
            images.append(np.asarray(Image.open(io.BytesIO(img["bytes"])).convert("RGB")))
            labels.append(label)
    return np.stack(images).astype(np.uint8), np.asarray(labels, dtype=np.int64)


def load_split(root: str | Path, train: bool, source: str = "torchvision", download: bool = True):
    root = Path(root)
    if source == "torchvision":
        return _load_torchvision(root, train, download)
    if source == "parquet":
        return _load_parquet(root, train)
    raise ValueError(f"Unknown data source: {source!r}")


def split_indices(n: int, val_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic, disjoint train/validation indices."""
    if not 0 < val_size < n:
        raise ValueError("val_size must be between 0 and n")
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[val_size:]), np.sort(perm[:val_size])


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader


def build_loaders(root: str | Path, source: str = "torchvision", batch_size: int = 64,
                  val_size: int = 5000, seed: int = 42, num_workers: int = 2) -> Loaders:
    x_train, y_train = load_split(root, train=True, source=source)
    x_test, y_test = load_split(root, train=False, source=source)
    tr_idx, va_idx = split_indices(len(x_train), val_size, seed)

    g = torch.Generator().manual_seed(seed)
    common = dict(batch_size=batch_size, num_workers=num_workers)
    return Loaders(
        train=DataLoader(ArrayDataset(x_train[tr_idx], y_train[tr_idx], train_transform()),
                         shuffle=True, generator=g, worker_init_fn=_seed_worker, **common),
        val=DataLoader(ArrayDataset(x_train[va_idx], y_train[va_idx]), shuffle=False, **common),
        test=DataLoader(ArrayDataset(x_test, y_test), shuffle=False, **common),
    )


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    import random

    random.seed(seed)
