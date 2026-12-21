"""CNN architectures used in the project.

``BetterCNN`` is the architecture from the original notebook, kept unchanged so
that saved weights (``better_cnn.pth``) remain loadable.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BetterCNN(nn.Module):
    """Two convolutional blocks (32 and 64 filters) followed by a small MLP head."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3) -> None:
        super().__init__()
        # Block 1: 32x32 -> 16x16
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # Block 2: 16x16 -> 8x8
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError(f"Expected input of shape (N, 3, 32, 32), got {tuple(x.shape)}")
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_model(path: str, map_location: str = "cpu") -> BetterCNN:
    """Load weights saved either as a raw ``state_dict`` or as a training checkpoint."""
    obj = torch.load(path, map_location=map_location, weights_only=True)
    state = obj.get("model_state", obj) if isinstance(obj, dict) else obj
    model = BetterCNN()
    model.load_state_dict(state)
    model.eval()
    return model
