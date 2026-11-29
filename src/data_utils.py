
import torch
import numpy as np

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


# CIFAR-10 image statistics
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed=42):
    """Set random seeds for reproducibility."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cifar10_loaders(
    batch_size=128,
    seed=42,
    data_dir=None,
    num_workers=2,
    augment=False
):
    """
    Load CIFAR-10 and create training, validation
    and test DataLoaders.

    Training set:   45,000 images
    Validation set:  5,000 images
    Test set:       10,000 images
    """

    if data_dir is None:
        data_dir = "/content/drive/MyDrive/COMP2000_A1/data"

    set_seed(seed)

    # Normalisation
    normalize = transforms.Normalize(
        CIFAR10_MEAN,
        CIFAR10_STD
    )

    # Training transformations
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomAffine(
                degrees=10,
                translate=(0.1, 0.1)
            ),
            transforms.ToTensor(),
            normalize
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            normalize
        ])

    # Validation and test transformations
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    # Separate dataset objects allow different
    # transformations with identical split indices.
    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    val_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=eval_transform
    )

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=eval_transform
    )

    # Reproducible training/validation split
    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(train_dataset),
        generator=generator
    ).tolist()

    train_indices = indices[:45000]
    val_indices = indices[45000:]

    train_subset = Subset(
        train_dataset,
        train_indices
    )

    val_subset = Subset(
        val_dataset,
        val_indices
    )

    # DataLoaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    print("CIFAR-10 dataset loaded successfully!")
    print("Training images:", len(train_subset))
    print("Validation images:", len(val_subset))
    print("Test images:", len(test_dataset))

    return train_loader, val_loader, test_loader
