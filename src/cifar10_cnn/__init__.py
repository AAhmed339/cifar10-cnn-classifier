"""Reproducible CIFAR-10 image classification with a compact PyTorch CNN."""

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

# The original notebook normalises every channel with mean=0.5 and std=0.5,
# which maps pixel values from [0, 1] to [-1, 1]. The pipeline keeps it so
# results stay comparable with the notebook.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

__all__ = ["CLASSES", "MEAN", "STD"]
