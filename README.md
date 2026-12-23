# MNIST Digit Classifier

A personal deep learning learning project focused on building foundational intuition—starting from tensor basics—and working toward handwritten digit classification on the MNIST dataset using PyTorch.

## Scope

- **Purpose:** Purely an educational project for learning deep learning concepts step by step.
- **Current Focus:** Practicing tensor operations and setting up the MNIST data loading, splitting, and visualization pipeline before moving on to model building, training, and evaluation.

## Current Status

- [x] Initialize project structure and Git repository
- [x] Practice PyTorch tensor fundamentals (`notebooks/tensor_basics.ipynb` — tensor creation, shapes, reshaping, matrix multiplication)
- [x] Load and explore the MNIST dataset (`notebooks/mnist_data_exploration.ipynb` — normalization, 50k/10k train/val split, `DataLoader` batching, class counts, sample visualization)
- [ ] Implement, train, and evaluate a baseline digit classifier

## Project Structure

```text
mnist-digit-classifier/
├── data/                              # Local MNIST dataset storage (gitignored, except .gitkeep)
├── models/                            # Saved model checkpoints/weights (gitignored, except .gitkeep)
├── notebooks/                         # Jupyter notebooks for step-by-step learning
│   ├── tensor_basics.ipynb            # PyTorch tensor shapes, reshaping, and matrix multiplication
│   └── mnist_data_exploration.ipynb   # MNIST loading, transforms, train/val/test loaders, and plots
├── src/                               # Reusable Python modules (scripts to be added later)
├── .gitignore
└── README.md
```
