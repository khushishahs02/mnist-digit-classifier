import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

from src.data import get_mnist_loaders
from src.engine import evaluate, fit, set_seed
from src.models import MNISTMLP, ProperCNN, SimpleCNN

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "mlp": MNISTMLP,
    "simple_cnn": SimpleCNN,
    "cnn": ProperCNN,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train an MNIST digit classifier.")
    parser.add_argument(
        "--model", choices=MODELS.keys(), default="cnn", help="Model architecture."
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply random rotation/translation augmentation to training data.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_mnist_loaders(
        batch_size=args.batch_size,
        data_dir=PROJECT_ROOT / "data",
        seed=args.seed,
        augment_train=args.augment,
    )

    model = MODELS[args.model]().to(device)
    criterion = nn.CrossEntropyLoss()

    if args.model == "mlp":
        lr = args.lr if args.lr is not None else 0.01
        optimizer = optim.SGD(model.parameters(), lr=lr)
    else:
        lr = args.lr if args.lr is not None else 0.001
        optimizer = optim.Adam(model.parameters(), lr=lr)

    checkpoint_path = PROJECT_ROOT / "models" / f"best_{args.model}.pth"
    fit(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        epochs=args.epochs,
        checkpoint_path=checkpoint_path,
    )

    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
