import numpy as np
import pytest

from cifar10_cnn.metrics import confusion_matrix, summarize, top_confusions

CLASSES = ("a", "b", "c")


def test_confusion_matrix_counts():
    cm = confusion_matrix([0, 0, 1, 2, 2, 2], [0, 1, 1, 2, 0, 2], num_classes=3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]
    assert cm.sum() == 6


def test_summary_matches_hand_calculation():
    cm = np.array([[1, 1, 0], [0, 1, 0], [1, 0, 2]])
    s = summarize(cm, CLASSES)
    assert s["accuracy"] == pytest.approx(4 / 6)
    assert s["per_class"]["a"]["precision"] == pytest.approx(0.5)
    assert s["per_class"]["a"]["recall"] == pytest.approx(0.5)
    assert s["per_class"]["b"]["precision"] == pytest.approx(0.5)
    assert s["per_class"]["b"]["recall"] == pytest.approx(1.0)
    assert s["per_class"]["c"]["f1"] == pytest.approx(0.8)
    assert s["per_class"]["c"]["support"] == 3


def test_summary_handles_class_never_predicted():
    cm = np.array([[2, 0], [2, 0]])
    s = summarize(cm, ("x", "y"))
    assert s["per_class"]["y"]["precision"] == 0.0
    assert s["per_class"]["y"]["f1"] == 0.0


def test_top_confusions_ignores_diagonal():
    cm = np.array([[50, 3, 0], [9, 40, 1], [0, 0, 60]])
    top = top_confusions(cm, CLASSES, k=2)
    assert top[0] == {"true": "b", "predicted": "a", "count": 9}
    assert top[1] == {"true": "a", "predicted": "b", "count": 3}


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0])
