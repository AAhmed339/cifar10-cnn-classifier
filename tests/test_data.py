import numpy as np
import pytest
import torch

from cifar10_cnn.data import ArrayDataset, eval_transform, split_indices, train_transform


def test_split_is_disjoint_complete_and_reproducible():
    tr, va = split_indices(50_000, 5_000, seed=42)
    assert len(tr) == 45_000 and len(va) == 5_000
    assert not set(tr) & set(va)
    assert len(set(tr) | set(va)) == 50_000
    tr2, va2 = split_indices(50_000, 5_000, seed=42)
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)
    _, va3 = split_indices(50_000, 5_000, seed=1)
    assert not np.array_equal(va, va3)


def test_split_rejects_bad_sizes():
    with pytest.raises(ValueError):
        split_indices(10, 10, seed=0)


def test_eval_transform_has_no_randomness():
    """Validation and test images must never be augmented."""
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(3, 32, 32, 3), dtype=np.uint8)
    ds = ArrayDataset(imgs, np.array([0, 1, 2]), eval_transform())
    torch.manual_seed(0)
    a = ds[1][0]
    torch.manual_seed(123)
    b = ds[1][0]
    assert torch.equal(a, b)


def test_normalisation_range():
    imgs = np.stack([np.zeros((32, 32, 3)), np.full((32, 32, 3), 255)]).astype(np.uint8)
    ds = ArrayDataset(imgs, np.array([0, 1]))
    assert torch.allclose(ds[0][0], torch.full((3, 32, 32), -1.0))
    assert torch.allclose(ds[1][0], torch.full((3, 32, 32), 1.0))


def test_train_transform_augments():
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(1, 32, 32, 3), dtype=np.uint8)
    ds = ArrayDataset(imgs, np.array([0]), train_transform())
    outs = {ds[0][0].sum().item() for _ in range(10)}
    assert len(outs) > 1


def test_dataset_validates_input():
    with pytest.raises(ValueError):
        ArrayDataset(np.zeros((2, 28, 28, 3), dtype=np.uint8), np.array([0, 1]))
    with pytest.raises(ValueError):
        ArrayDataset(np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([0]))
