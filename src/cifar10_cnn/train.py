"""Train BetterCNN on CIFAR-10 with a fixed seed and a held-out validation set.

Example::

    python -m cifar10_cnn.train --epochs 15 --data-dir data
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import build_loaders
from .model import BetterCNN, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.size(0)
    return total_loss / seen, correct / seen


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--source", choices=["torchvision", "parquet"], default="torchvision")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="models/better_cnn.pt")
    ap.add_argument("--history", default="reports/history.json")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders = build_loaders(args.data_dir, args.source, args.batch_size, seed=args.seed,
                            num_workers=args.workers)

    model = BetterCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    print(f"BetterCNN: {count_parameters(model):,} parameters on {device}")

    history, best_acc = [], -1.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders.train, criterion, optimizer, device)
        va_loss, va_acc = run_epoch(model, loaders.val, criterion, device=device)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
               "val_loss": va_loss, "val_acc": va_acc, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {epoch:2d}  train {tr_loss:.4f}/{tr_acc:.3f}  "
              f"val {va_loss:.4f}/{va_acc:.3f}  ({row['seconds']}s)")
        if va_acc > best_acc:  # model selection uses validation data only
            best_acc = va_acc
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_acc": va_acc, "config": vars(args)}, args.out)

    Path(args.history).parent.mkdir(parents=True, exist_ok=True)
    Path(args.history).write_text(json.dumps(history, indent=2))
    print(f"Best validation accuracy {best_acc:.4f}; checkpoint saved to {args.out}")


if __name__ == "__main__":
    main()
