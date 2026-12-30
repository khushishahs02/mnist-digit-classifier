# MNIST Digit Classifier

A personal deep learning learning project focused on building foundational intuition—from PyTorch tensor basics to classifying handwritten MNIST digits with a Convolutional Neural Network (CNN).

## Scope

- **Purpose:** Purely an educational project for learning deep learning concepts step by step.
- **Approach:** One idea per notebook in `notebooks/` backed by shared helper modules in `src/` (`data.py`, `models.py`, `engine.py`).

## Setup

```powershell
pip install -r requirements.txt
```

## Project Structure

```text
mnist-digit-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/                        # Learning log, one idea per notebook
│   ├── 01_tensor_basics.ipynb        # Tensor shapes, indexing, reshaping, matrix multiplication
│   ├── 02_data_exploration.ipynb     # MNIST split sizes, class balance, sample digit plots
│   ├── 03_mlp_baseline.ipynb         # Two-layer MLP baseline trained with SGD
│   ├── 04_cnn.ipynb                  # Manual 2D conv, SimpleCNN shape check, ProperCNN + augmentation
│   └── 05_error_analysis.ipynb       # Confusion matrix and misclassified digit inspection
├── src/
│   ├── data.py                       # Transforms, train/val/test split, DataLoaders
│   ├── models.py                     # MNISTMLP, SimpleCNN, and ProperCNN classes
│   └── engine.py                     # set_seed, train_one_epoch, evaluate, fit
├── models/                           # Saved checkpoints (gitignored)
├── results/                          # Training curves, confusion matrix, plots
└── data/                             # Local MNIST dataset cache (gitignored)
```
