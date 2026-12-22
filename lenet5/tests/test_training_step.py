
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
            image,
            params,
            prototypes,
        )

        loss, _ = rbf_bootstrap_loss(
            distances,
            int(label),
        )

        total_loss += loss

    return total_loss / len(images)


def test_training_step():

    # 1. Load a small subset of MNIST.
    x_train, y_train, _, _ = load_mnist()

    batch_size = 4

    images = preprocess_images(
        x_train[:batch_size]
    )[:, 0]

    labels = y_train[:batch_size]

    assert images.shape == (batch_size, 32, 32)
    assert images.dtype == np.float32

    # 2. Initialize network and prototypes.
    params = initialize_lenet(seed=42)
    prototypes = build_digit_prototypes()

    original_prototypes = prototypes.copy()

    # 3. Measure loss before training.
    loss_before = evaluate_loss(
        params,
        prototypes,
        images,
        labels,
    )

    print("\nInitial average loss:", loss_before)

    # 4. Perform one mini-batch update.
    learning_rate = 1e-6

    loss_during_training = train_batch(
        params,
        prototypes,
        images,
        labels,
        learning_rate,
    )

    print("Training batch loss:", loss_during_training)

    # 5. Evaluate the same batch after updating.
    loss_after = evaluate_loss(
        params,
        prototypes,
        images,
        labels,
    )

    print("Average loss after update:", loss_after)

    # 6. Verify prototypes were not updated.
    assert np.array_equal(
        prototypes,
        original_prototypes,
    )

    # 7. Verify parameters remain finite.
    for layer in params.values():
        for value in layer.values():
            if isinstance(value, list):
                for array in value:
                    assert np.all(np.isfinite(array))
            else:
                assert np.all(np.isfinite(value))

    assert np.isfinite(loss_after)

    print("\nPrototype immutability passed.")
    print("Parameter finiteness passed.")

    if loss_after < loss_before:
        print("Batch loss decreased after the update.")
    else:
        print("Batch loss did not decrease; investigate update scale.")

    print("\nFirst real training-step test completed!")


if __name__ == "__main__":
    test_training_step()
