
import numpy as np


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """
    Convert MNIST images from (N, 28, 28) uint8
    to (N, 1, 32, 32) float32.
    """

    # Step 1: Convert uint8 pixels to float32
    images = images.astype(np.float32)

    # Step 2: Normalize pixels from [0, 255] to [0, 1]
    images = images / 255.0

    # Step 3: Add a 2-pixel border on each side
    images = np.pad(
        images,
        pad_width=((0, 0), (2, 2), (2, 2)),
        mode="constant",
        constant_values=0.0,
    )

    # Step 4: Add grayscale channel dimension
    images = images[:, np.newaxis, :, :]

    return images


def preprocess_labels(labels: np.ndarray) -> np.ndarray:
    """
    Convert labels to int64.
    """
    return labels.astype(np.int64)
