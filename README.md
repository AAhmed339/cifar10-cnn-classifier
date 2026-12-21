# CIFAR-10 CNN Image Classifier

**English** · [العربية](README.ar.md)

A compact convolutional neural network in PyTorch that classifies 32×32 colour images into the ten CIFAR-10 classes, trained and evaluated with a reproducible, leakage-free protocol. The trained network also runs entirely in the browser, with no server and no ML library, in an interactive demo.

![CIFAR-10 CNN Lab: the classifier running in the browser on a real test image](assets/demo-classifier.png)

**Live demo:** https://aahmed339.github.io/cifar10-cnn-classifier/

## Business problem and objectives

Image classification sits behind product tagging, visual search and quality inspection. Before a model like this is trusted, a team needs to know more than one accuracy number: which classes it confuses, whether training is stable, and whether the reported score can be reproduced. This project aims to:

- train a small CNN (591K parameters) that runs on an ordinary CPU,
- report honest test results: the test set is used once, for the final evaluation only,
- explain errors with a confusion matrix, per-class metrics and real misclassified images,
- make every result reproducible from one command and a fixed seed.

## Results

Measured on the 10,000 official CIFAR-10 test images, none of which were seen during training or model selection.

| Metric | Value |
| --- | --- |
| Test accuracy | **79.73%** |
| Macro F1 | 0.797 |
| Validation accuracy (best epoch 14 of 15) | 79.68% |
| Parameters | 591,274 |
| Training time | about 13 minutes on a 4-core CPU, no GPU |

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| airplane | 78.9% | 83.1% | 0.810 |
| automobile | 90.5% | 90.9% | 0.907 |
| bird | 71.4% | 68.4% | 0.699 |
| cat | 62.7% | 64.0% | 0.633 |
| deer | 75.1% | 76.2% | 0.757 |
| dog | 73.9% | 68.5% | 0.711 |
| frog | 80.7% | 86.8% | 0.837 |
| horse | 86.4% | 81.9% | 0.841 |
| ship | 88.3% | 89.5% | 0.889 |
| truck | 89.2% | 88.0% | 0.886 |

### Findings

- **Vehicles are the easy part.** Automobile, ship and truck all pass 88% recall. Their shapes and backgrounds (roads, water) are distinctive even at 32×32 pixels.
- **Cat and dog are the main weakness.** 171 dog images were labelled cat and 124 cat images were labelled dog. Together they account for 15% of all test errors. Cat is the hardest class, at 64% recall.
- **Birds get mixed up with deer and airplanes** (71 and 64 test images). Birds against sky look like aircraft, and birds on grass look like deer, so the model leans on the background.
- **No overfitting at this size.** Validation loss kept falling with training loss for all 15 epochs (0.578 at the end), so a larger network or longer training is the natural next step.

![Learning curves](reports/figures/learning_curves.png)

![Confusion matrix on the test set](reports/figures/confusion_matrix.png)

| Per-class accuracy | Interactive confusion explorer |
| --- | --- |
| ![Per-class recall](reports/figures/per_class_accuracy.png) | ![Confusion explorer in the demo](assets/demo-confusion.png) |

### Prediction examples

Random test images, with the predicted class, its confidence and the true label (green is correct, red is wrong):

![Sample predictions](reports/figures/sample_predictions.png)

The most confident mistakes are often images that are ambiguous at this resolution:

![Most confident mistakes](reports/figures/confident_mistakes.png)

## Interactive demo

The demo in [`docs/`](docs/) loads the trained weights (2.4 MB) and runs the same network in plain JavaScript:

- classify 60 real test images (6 per class) or upload your own photo; images never leave the device,
- see the probability for each of the ten classes and whether the prediction matches the true label,
- filter the gallery to correct predictions or mistakes,
- explore the confusion matrix cell by cell, and the recall per class,
- switch between English and Arabic (right-to-left layout); works on desktop and mobile.

The JavaScript forward pass is checked against PyTorch: on all 60 gallery images it gives the same class, with probabilities within 1e-6.

| Arabic interface | Mobile |
| --- | --- |
| ![Arabic interface](assets/demo-arabic.png) | <img src="assets/demo-mobile.png" alt="Mobile layout" width="300"> |

## Model

`BetterCNN`, the architecture from the original notebook, unchanged:

```
Input 3×32×32
→ Conv 3×3 (32) → ReLU → Conv 3×3 (32) → ReLU → MaxPool 2×2      # 32×16×16
→ Conv 3×3 (64) → ReLU → Conv 3×3 (64) → ReLU → MaxPool 2×2      # 64×8×8
→ Flatten → Dropout 0.3 → Linear 4096→128 → ReLU → Linear 128→10
```

Training: Adam (learning rate 0.001) with cosine decay, batch size 64, 15 epochs, random crop (padding 4) and horizontal flip on training images only. Inputs are normalised with mean 0.5 and std 0.5 per channel, as in the notebook.

## Evaluation protocol

| Split | Images | Used for |
| --- | --- | --- |
| Train | 45,000 | weight updates, with augmentation |
| Validation | 5,000 (held out from the training set, seed 42) | choosing the best epoch |
| Test | 10,000 (official test set) | the final numbers above, once |

The original notebook evaluated test images through the training transform, so random crops and flips were applied at test time, and it had no validation set. The pipeline fixes both: evaluation images are only normalised, and model selection never sees the test set.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton: 60,000 colour images of 32×32 pixels in 10 balanced classes (50,000 training, 10,000 test). It is downloaded on first use and is not stored in this repository. The same data is mirrored on Hugging Face as [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10), which the pipeline can also read.

## Installation and usage

```bash
git clone https://github.com/AAhmed339/cifar10-cnn-classifier.git
cd cifar10-cnn-classifier
pip install -e ".[dev]"     # for a CPU-only machine, install torch from https://download.pytorch.org/whl/cpu first

# 1. Train (downloads CIFAR-10 to ./data on first run)
python -m cifar10_cnn.train --epochs 15

# 2. Evaluate on the test set and redraw every figure in reports/
python -m cifar10_cnn.evaluate

# 3. Export weights and gallery for the browser demo
python -m cifar10_cnn.export_web

# Run the demo locally
python -m http.server --directory docs 8000   # then open http://localhost:8000

# Tests
pytest
```

To read the Hugging Face parquet copy instead of the original archive, add `--source parquet --data-dir <folder with the parquet files>` to the three commands.

The trained checkpoint is included at [`models/better_cnn.pt`](models/better_cnn.pt), so steps 2 and 3 work without retraining. `load_model` also accepts the plain `state_dict` files saved by the notebook (`better_cnn.pth`).

## Tests

`pytest` runs 18 tests, also on every push through GitHub Actions:

- model output shape, parameter count, input validation and deterministic inference,
- loading both checkpoint formats,
- train/validation split: disjoint, complete and reproducible from the seed,
- no augmentation on evaluation images, and correct normalisation range,
- confusion matrix, precision, recall and F1 against hand-calculated values,
- exported weights identical to PyTorch, and the JavaScript forward pass matching PyTorch.

## Project structure

```
cifar10-cnn-classifier/
├── cifar10_cnn_classifier.ipynb   original exploration notebook
├── src/cifar10_cnn/               model, data, training, evaluation, web export
├── tests/                         automated tests
├── models/better_cnn.pt           trained checkpoint
├── reports/                       metrics.json, history.json, figures/
├── docs/                          browser demo (GitHub Pages)
└── assets/                        screenshots of the demo
```

## Technologies

Python, PyTorch, torchvision, NumPy, Matplotlib, pytest, vanilla JavaScript (Canvas API), GitHub Actions, GitHub Pages.

## Author

**Ahmed Aljabri**
Data Analytics | Business Intelligence | Artificial Intelligence

- GitHub: [AAhmed339](https://github.com/AAhmed339)
- Portfolio: [aahmed339.github.io](https://aahmed339.github.io)
