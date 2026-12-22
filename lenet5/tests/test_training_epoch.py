
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from prototypes import build_digit_prototypes
from network import lenet_forward
from losses import rbf_bootstrap_loss
from training import train_epoch



def assert_all_finite(value, path="params"):
    if isinstance(value, dict):
        for key, child in value.items():
            assert_all_finite(child, f"{path}.{key}")

    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            assert_all_finite(child, f"{path}[{index}]")

    else:
        array = np.asarray(value)

        assert np.issubdtype(array.dtype, np.number), (
            f"Non-numeric parameter found at {path}: {array.dtype}"
        )

        assert np.all(np.isfinite(array)), (
            f"Non-finite value found at {path}"
        )


def evaluate(params, prototypes, images, labels):
    total_loss = 0.0
    correct = 0

    for image, label in zip(images, labels):
        distances, _ = lenet_forward(image, params, prototypes)

        loss, _ = rbf_bootstrap_loss(distances, int(label))
        total_loss += loss

        prediction = int(np.argmin(distances))

        if prediction == int(label):
            correct += 1

    average_loss = total_loss / len(images)
    accuracy = correct / len(images)

    return average_loss, accuracy


def test_training_epoch():
    x_train, y_train, _, _ = load_mnist()

    # Select a reproducible, shuffled subset.
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(x_train))

    train_indices = indices[:16]
    validation_indices = indices[16:24]

    train_images = preprocess_images(
        x_train[train_indices]
    )[:, 0]

    train_labels = y_train[train_indices]

    validation_images = preprocess_images(
        x_train[validation_indices]
    )[:, 0]

    validation_labels = y_train[validation_indices]

    params = initialize_lenet(seed=42)
    prototypes = build_digit_prototypes()

    initial_train_loss, initial_train_accuracy = evaluate(
        params, prototypes, train_images, train_labels
    )

    initial_val_loss, initial_val_accuracy = evaluate(
        params, prototypes, validation_images, validation_labels
    )

    print("\nBefore training")
    print(f"Training loss: {initial_train_loss:.6f}")
    print(f"Training accuracy: {initial_train_accuracy:.2%}")
    print(f"Validation loss: {initial_val_loss:.6f}")
    print(f"Validation accuracy: {initial_val_accuracy:.2%}")

    # One complete epoch.
    epoch_loss = train_epoch(
        params=params,
        prototypes=prototypes,
        images=train_images,
        labels=train_labels,
        learning_rate=1e-6,
        batch_size=4,
        seed=42
    )

    train_loss, train_accuracy = evaluate(
        params, prototypes, train_images, train_labels
    )

    val_loss, val_accuracy = evaluate(
        params, prototypes, validation_images, validation_labels
    )

    print("\nAfter one epoch")
    print(f"Average batch loss: {epoch_loss:.6f}")
    print(f"Training loss: {train_loss:.6f}")
    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Validation loss: {val_loss:.6f}")
    print(f"Validation accuracy: {val_accuracy:.2%}")

    assert np.isfinite(epoch_loss)
    assert np.isfinite(train_loss)
    assert np.isfinite(val_loss)

    assert_all_finite(params)

    print("\nMini-batch epoch test passed!")


if __name__ == "__main__":
    test_training_epoch()
