
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images

from initialization import initialize_lenet
from prototypes import build_digit_prototypes
from network import lenet_forward
from losses import rbf_bootstrap_loss
from training import train_batch


def evaluate_loss(params, prototypes, images, labels):
    total_loss = 0.0

    for image, label in zip(images, labels):
        distances, _ = lenet_forward(
            image, params, prototypes
        )

        loss, _ = rbf_bootstrap_loss(
            distances, int(label)
        )

        total_loss += loss

    return total_loss / len(images)


def test_overfit_small_batch():
    x_train, y_train, _, _ = load_mnist()

    batch_size = 4

    images = preprocess_images(
        x_train[:batch_size]
    )[:, 0]

    labels = y_train[:batch_size]

    params = initialize_lenet(seed=42)
    prototypes = build_digit_prototypes()

    initial_prototypes = prototypes.copy()

    learning_rate = 1e-6
    steps = 10

    initial_loss = evaluate_loss(
        params, prototypes, images, labels
    )

    print("\nInitial loss:", initial_loss)

    for step in range(steps):
        train_batch(
            params,
            prototypes,
            images,
            labels,
            learning_rate,
        )

        current_loss = evaluate_loss(
            params, prototypes, images, labels
        )

        print(
            f"Step {step + 1:02d}/{steps} "
            f"| Loss: {current_loss:.6f}"
        )

    final_loss = evaluate_loss(
        params, prototypes, images, labels
    )

    assert final_loss < initial_loss, (
        "Training did not reduce the loss."
    )

    assert np.array_equal(
        prototypes, initial_prototypes
    )

    print("\nInitial loss:", initial_loss)
    print("Final loss:", final_loss)
    print("Small-batch overfitting test passed!")


if __name__ == "__main__":
    test_overfit_small_batch()
