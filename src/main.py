from pathlib import Path

from dataset import load_mnist


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    train_loader, validation_loader, test_loader = load_mnist(data_dir)

    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(validation_loader.dataset)}")
    print(f"Test images: {len(test_loader.dataset)}")

    images, labels = next(iter(train_loader))

    print(f"Images shape: {list(images.shape)}")
    print(f"Labels shape: {list(labels.shape)}")
    print(f"Pixel range: {images.min().item():.1f} - {images.max().item():.1f}")
    print(f"First label: {labels[0].item()}")


if __name__ == "__main__":
    main()
