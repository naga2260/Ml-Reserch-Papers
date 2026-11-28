
from pathlib import Path
import gzip
import struct
from urllib.request import urlretrieve

import numpy as np
import matplotlib.pyplot as plt


DATA_DIR = Path("data/raw/mnist")

BASE_URL = (
    "https://storage.googleapis.com/"
    "cvdf-datasets/mnist/"
)

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def download_mnist():
    """Download the compressed MNIST files."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES.values():
        filepath = DATA_DIR / filename

        if filepath.exists():
            print(f"Already downloaded: {filename}")
            continue

        url = BASE_URL + filename

        print(f"Downloading: {filename}")
        urlretrieve(url, filepath)

        print(f"Saved to: {filepath}")


def load_images(filepath):
    """Read an IDX image file into a NumPy array."""

    with gzip.open(filepath, "rb") as file:
        magic, count, rows, cols = struct.unpack(
            ">IIII", file.read(16)
        )

        if magic != 2051:
            raise ValueError("Invalid image file format")

        image_data = np.frombuffer(
            file.read(),
            dtype=np.uint8
        )

    images = image_data.reshape(count, rows, cols)

    return images


def load_labels(filepath):
    """Read an IDX label file into a NumPy array."""

    with gzip.open(filepath, "rb") as file:
        magic, count = struct.unpack(
            ">II", file.read(8)
        )

        if magic != 2049:
            raise ValueError("Invalid label file format")

        labels = np.frombuffer(
            file.read(),
            dtype=np.uint8
        )

    if len(labels) != count:
        raise ValueError("Label count mismatch")

    return labels


def load_mnist():
    """Download and load the complete MNIST dataset."""

    download_mnist()

    x_train = load_images(
        DATA_DIR / FILES["train_images"]
    )

    y_train = load_labels(
        DATA_DIR / FILES["train_labels"]
    )

    x_test = load_images(
        DATA_DIR / FILES["test_images"]
    )

    y_test = load_labels(
        DATA_DIR / FILES["test_labels"]
    )

    return x_train, y_train, x_test, y_test


def visualize_samples(images, labels):
    """Display the first ten images."""

    fig, axes = plt.subplots(
        2, 5, figsize=(10, 5)
    )

    for index, axis in enumerate(axes.flat):
        axis.imshow(
            images[index],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axis.set_title(
            f"Label: {labels[index]}"
        )

        axis.axis("off")

    plt.tight_layout()

    Path("results").mkdir(exist_ok=True)

    plt.savefig(
        "results/mnist_samples.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":

    x_train, y_train, x_test, y_test = load_mnist()

    print("\n========== MNIST DATASET ==========")

    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)

    print("Test images:", x_test.shape)
    print("Test labels:", y_test.shape)

    print("\nImage dtype:", x_train.dtype)

    print("Minimum pixel:", x_train.min())
    print("Maximum pixel:", x_train.max())

    print("\nFirst training label:", y_train[0])

    print("\nFirst image:")
    print(x_train[0])

    visualize_samples(x_train, y_train)
