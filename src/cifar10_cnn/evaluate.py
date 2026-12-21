"""Evaluate a trained checkpoint on the official CIFAR-10 test set and draw the report figures.

Example::

    python -m cifar10_cnn.evaluate --checkpoint models/better_cnn.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from torch.utils.data import DataLoader

from . import CLASSES
from .data import ArrayDataset, load_split
from .metrics import confusion_matrix, predict, summarize, top_confusions
from .model import count_parameters, load_model

INK = "#14213d"
MUTED = "#5c677d"
GRID = "#e3e7ee"
TEAL = "#1f8a8a"
CORAL = "#d1495b"
AMBER = "#edae49"
CMAP = LinearSegmentedColormap.from_list("lens", ["#f7f9fc", "#9fd3c7", TEAL, INK])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def plot_learning_curves(history: list[dict], path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [h["train_loss"] for h in history], color=AMBER, lw=2.2, label="train")
    a1.plot(ep, [h["val_loss"] for h in history], color=TEAL, lw=2.2, label="validation")
    a1.set(title="Cross-entropy loss", xlabel="epoch")
    a2.plot(ep, [100 * h["train_acc"] for h in history], color=AMBER, lw=2.2, label="train")
    a2.plot(ep, [100 * h["val_acc"] for h in history], color=TEAL, lw=2.2, label="validation")
    best = max(history, key=lambda h: h["val_acc"])
    a2.scatter([best["epoch"]], [100 * best["val_acc"]], s=60, color=CORAL, zorder=3)
    a2.annotate(f"best {100 * best['val_acc']:.1f}% (epoch {best['epoch']})",
                (best["epoch"], 100 * best["val_acc"]), textcoords="offset points",
                xytext=(-10, -22), ha="right", color=CORAL, fontsize=9)
    a2.set(title="Accuracy (%)", xlabel="epoch")
    for a in (a1, a2):
        a.grid(color=GRID, lw=0.8)
        a.legend(frameon=False)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 7))
    ax.imshow(norm, cmap=CMAP, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = norm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if v > 0.5 else INK)
    ax.set_xticks(range(10), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set(xlabel="predicted class", ylabel="true class",
           title="Confusion matrix on the 10,000 test images (row %)")
    ax.spines[:].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def plot_per_class(summary: dict, path: Path) -> None:
    rec = np.array([summary["per_class"][c]["recall"] for c in CLASSES]) * 100
    order = np.argsort(rec)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = [CORAL if rec[i] < 100 * summary["accuracy"] else TEAL for i in order]
    ax.barh([CLASSES[i] for i in order], rec[order], color=colors, height=0.62)
    ax.axvline(100 * summary["accuracy"], color=INK, ls="--", lw=1)
    ax.text(100 * summary["accuracy"] + 0.5, -0.9, f"overall {100 * summary['accuracy']:.1f}%",
            color=INK, fontsize=9)
    for k, i in enumerate(order):
        ax.text(rec[i] + 0.6, k, f"{rec[i]:.1f}", va="center", fontsize=9, color=INK)
    ax.set(xlim=(0, 105), xlabel="recall (%)", title="Accuracy per class on the test set")
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.savefig(path)
    plt.close(fig)


def plot_examples(images, labels, preds, probs, idx, path: Path, title: str, cols: int = 8) -> None:
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.55, rows * 1.95))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, i in zip(np.ravel(axes), idx):
        ok = preds[i] == labels[i]
        ax.imshow(images[i], interpolation="nearest")
        ax.set_title(f"{CLASSES[preds[i]]} {100 * probs[i, preds[i]]:.0f}%\ntrue: {CLASSES[labels[i]]}",
                     fontsize=8.5, color=TEAL if ok else CORAL, fontweight="normal")
    fig.suptitle(title, color=INK, fontweight="bold", y=1.0)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="models/better_cnn.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--source", choices=["torchvision", "parquet"], default="torchvision")
    ap.add_argument("--history", default="reports/history.json")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--seed", type=int, default=7, help="seed for picking example images")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.checkpoint)
    x_test, y_test = load_split(args.data_dir, train=False, source=args.source)
    loader = DataLoader(ArrayDataset(x_test, y_test), batch_size=256, shuffle=False)
    labels, preds, probs = predict(model, loader)

    cm = confusion_matrix(labels, preds)
    summary = summarize(cm, CLASSES)
    summary.update({
        "test_images": int(len(labels)),
        "parameters": count_parameters(model),
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_confusions(cm, CLASSES),
    })
    history_path = Path(args.history)
    if history_path.exists():
        history = json.loads(history_path.read_text())
        best = max(history, key=lambda h: h["val_acc"])
        summary.update({"epochs_trained": len(history), "best_epoch": best["epoch"],
                        "val_accuracy": best["val_acc"]})
        plot_learning_curves(history, fig_dir / "learning_curves.png")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    plot_confusion(cm, fig_dir / "confusion_matrix.png")
    plot_per_class(summary, fig_dir / "per_class_accuracy.png")
    rng = np.random.default_rng(args.seed)
    plot_examples(x_test, labels, preds, probs, rng.choice(len(labels), 16, replace=False),
                  fig_dir / "sample_predictions.png", "Random test images: prediction, confidence and truth")
    wrong = np.flatnonzero(preds != labels)
    confident_wrong = wrong[np.argsort(-probs[wrong, preds[wrong]])][:16]
    plot_examples(x_test, labels, preds, probs, confident_wrong, fig_dir / "confident_mistakes.png",
                  "Most confident mistakes")

    print(f"Test accuracy {100 * summary['accuracy']:.2f}%  macro-F1 {summary['macro_f1']:.4f}")
    for c in CLASSES:
        print(f"  {c:<11} recall {100 * summary['per_class'][c]['recall']:.1f}%")


if __name__ == "__main__":
    main()
