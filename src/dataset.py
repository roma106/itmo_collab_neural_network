from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def load_mnist(
    data_dir: Path, batch_size: int = 128, seed: int = 42
) -> tuple[DataLoader, DataLoader, DataLoader]:
    transform = transforms.ToTensor()

    training_data = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_data = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    # Keep validation separate from the final test set.
    train_data, validation_data = random_split(
        training_data, [55000, 5000], generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(validation_data, batch_size=batch_size)
    test_loader = DataLoader(test_data, batch_size=batch_size)

<<<<<<< HEAD
    return train_loader, validation_loader, test_loader
=======
    return train_loader, validation_loader, test_loader
>>>>>>> 49187a4bb54050d83e320bd7d562e23ee20c573b
