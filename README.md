# MNIST Digit Classifier

A personal deep learning learning project focused on building foundational intuition—from PyTorch tensor basics to MLP and CNN handwritten digit classifiers on MNIST.

## Scope

- **Purpose:** Purely an educational project for learning deep learning concepts step by step.
- **Approach:** One idea per notebook in `notebooks/` backed by shared, reusable code in `src/`.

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
│   ├── engine.py                     # set_seed, train_one_epoch, evaluate, fit
│   └── train.py                      # Optional CLI training entrypoint
├── models/                           # Saved checkpoints (gitignored)
├── results/                          # Training curves, confusion matrix, plots
└── data/                             # Local MNIST dataset cache (gitignored)
```

## Optional CLI Training

Run training from the project root:

```powershell
python -m src.train --model mlp --epochs 10
python -m src.train --model cnn --epochs 10 --augment
```
