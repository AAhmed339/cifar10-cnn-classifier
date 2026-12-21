"""Export the trained weights and a gallery of real test images for the browser demo.

The demo in ``docs/`` runs the network in plain JavaScript, so it only needs:

* ``weights.bin``  float32 tensors, concatenated in the order listed in ``model.json``
* ``model.json``   tensor shapes, offsets, class names and the measured test metrics
* ``gallery.png``  a sprite of real CIFAR-10 test images (32x32 each)
* ``gallery.json`` their true labels and the PyTorch probabilities, used to check the
  JavaScript forward pass against PyTorch
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from . import CLASSES, MEAN, STD
from .data import ArrayDataset, load_split
from .metrics import predict
from .model import load_model

LAYERS = ["conv1", "conv2", "conv3", "conv4", "fc1", "fc2"]


def export_weights(model, out: Path) -> dict:
    state = model.state_dict()
    tensors, chunks, offset = [], [], 0
    for layer in LAYERS:
        for kind in ("weight", "bias"):
            arr = state[f"{layer}.{kind}"].detach().cpu().numpy().astype("<f4")
            tensors.append({"name": f"{layer}.{kind}", "shape": list(arr.shape), "offset": offset,
                            "length": int(arr.size)})
            chunks.append(arr.ravel())
            offset += arr.size
    (out / "weights.bin").write_bytes(np.concatenate(chunks).tobytes())
    return {"tensors": tensors, "total_floats": int(offset)}


def pick_gallery(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    picks = [rng.choice(np.flatnonzero(labels == c), per_class, replace=False) for c in range(len(CLASSES))]
    # interleave classes so the grid is mixed
    return np.stack(picks, axis=1).ravel()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="models/better_cnn.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--source", choices=["torchvision", "parquet"], default="torchvision")
    ap.add_argument("--metrics", default="reports/metrics.json")
    ap.add_argument("--out", default="docs/model")
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint)
    manifest = export_weights(model, out)

    x_test, y_test = load_split(args.data_dir, train=False, source=args.source)
    idx = pick_gallery(y_test, args.per_class, args.seed)
    imgs, labels = x_test[idx], y_test[idx]
    _, preds, probs = predict(model, DataLoader(ArrayDataset(imgs, labels), batch_size=len(idx)))

    cols = 10
    rows = int(np.ceil(len(idx) / cols))
    sprite = np.zeros((rows * 32, cols * 32, 3), dtype=np.uint8)
    for k, img in enumerate(imgs):
        r, c = divmod(k, cols)
        sprite[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32] = img
    Image.fromarray(sprite).save(out / "gallery.png")

    (out / "gallery.json").write_text(json.dumps({
        "columns": cols,
        "items": [{"test_index": int(i), "label": int(l), "pred": int(p),
                   "probs": [round(float(v), 6) for v in pr]}
                  for i, l, p, pr in zip(idx, labels, preds, probs)],
    }))

    metrics = json.loads(Path(args.metrics).read_text()) if Path(args.metrics).exists() else {}
    manifest.update({"classes": list(CLASSES), "mean": list(MEAN), "std": list(STD),
                     "metrics": {k: metrics[k] for k in ("accuracy", "macro_f1", "test_images",
                                 "parameters", "epochs_trained", "best_epoch", "val_accuracy",
                                 "confusion_matrix", "per_class", "top_confusions") if k in metrics}})
    (out / "model.json").write_text(json.dumps(manifest))
    print(f"Exported {manifest['total_floats']:,} weights and {len(idx)} gallery images to {out}")


if __name__ == "__main__":
    main()
