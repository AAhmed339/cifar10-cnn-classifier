"""Evaluation helpers that work on plain arrays, so they are easy to test."""
from __future__ import annotations

import numpy as np
import torch


def confusion_matrix(y_true, y_pred, num_classes: int = 10) -> np.ndarray:
    """Rows are true classes, columns are predicted classes."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def summarize(cm: np.ndarray, classes) -> dict:
    """Accuracy plus per-class precision, recall and F1 from a confusion matrix."""
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    per_class = {
        c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for c, p, r, f, s in zip(classes, precision, recall, f1, support)
    }
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
    }


def top_confusions(cm: np.ndarray, classes, k: int = 5) -> list[dict]:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:k]
    out = []
    for flat in order:
        i, j = np.unravel_index(flat, cm.shape)
        out.append({"true": classes[i], "predicted": classes[j], "count": int(off[i, j])})
    return out


@torch.no_grad()
def predict(model, loader, device: str = "cpu"):
    """Return (labels, predictions, probabilities) for a whole loader."""
    model.eval()
    labels, preds, probs = [], [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1).cpu()
        labels.append(y)
        probs.append(p)
        preds.append(p.argmax(1))
    return torch.cat(labels).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy()
