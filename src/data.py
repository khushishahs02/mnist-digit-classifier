from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def get_transforms(augment: bool = False) -> transforms.Compose:
    """Build preprocessing transforms for MNIST images."""
    steps = []
    if augment:
        steps.extend([
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08)),
        ])
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])
    return transforms.Compose(steps)


def get_mnist_datasets(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    val_size: int = 10000,
    seed: int = 42,
    augment_train: bool = False,
):
    """Download MNIST (if needed) and return train, validation, and test datasets."""
    root = str(data_dir)
    eval_transform = get_transforms(augment=False)
    train_transform = get_transforms(augment=augment_train)

    full_train_clean = datasets.MNIST(
        root=root, train=True, download=True, transform=eval_transform
    )
    if augment_train:
        full_train_for_split = datasets.MNIST(
            root=root, train=True, download=True, transform=train_transform
        )
    else:
        full_train_for_split = full_train_clean

    test_dataset = datasets.MNIST(
        root=root, train=False, download=True, transform=eval_transform
    )

    train_size = len(full_train_clean) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        range(len(full_train_clean)), [train_size, val_size], generator=generator
    )

    train_dataset = Subset(full_train_for_split, train_subset.indices)
    val_dataset = Subset(full_train_clean, val_subset.indices)
    return train_dataset, val_dataset, test_dataset


def get_mnist_loaders(
    batch_size: int = 64,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    val_size: int = 10000,
    seed: int = 42,
    augment_train: bool = False,
):
    """Create train, validation, and test DataLoaders for MNIST."""
    train_dataset, val_dataset, test_dataset = get_mnist_datasets(
        data_dir=data_dir,
        val_size=val_size,
        seed=seed,
        augment_train=augment_train,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
