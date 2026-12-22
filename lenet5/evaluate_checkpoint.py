
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from checkpoint import load_checkpoint
from network import lenet_forward


def main():
    # Recreate exactly the same validation split.
    x_train, y_train, _, _ = load_mnist()

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(x_train))

    validation_indices = indices[64:96]

    images = preprocess_images(
        x_train[validation_indices]
    )[:, 0]

    labels = y_train[validation_indices]

    # Load the best checkpoint.
    template = initialize_lenet(seed=999)

    params, prototypes, epoch, val_loss = load_checkpoint(
        "results/checkpoints/best_lenet5.npz",
        template,
    )

    confusion = np.zeros((10, 10), dtype=np.int64)

    for image, label in zip(images, labels):
        distances, _ = lenet_forward(
            image,
            params,
            prototypes,
        )

        prediction = int(np.argmin(distances))
        confusion[int(label), prediction] += 1

    correct = np.trace(confusion)
    total = np.sum(confusion)

    print("\nLoaded checkpoint")
    print("Best epoch:", epoch)
    print("Saved validation loss:", val_loss)

    print("\nConfusion matrix")
    print("Rows = actual digits | Columns = predicted digits")
    print(confusion)

    print("\nPer-digit results")

    for digit in range(10):
        support = int(np.sum(confusion[digit]))
        digit_correct = int(confusion[digit, digit])

        if support > 0:
            accuracy = digit_correct / support
            print(
                f"Digit {digit}: "
                f"{digit_correct}/{support} correct "
                f"({accuracy:.2%})"
            )
        else:
            print(f"Digit {digit}: No validation examples")

    print(
        f"\nOverall accuracy: {correct}/{total} "
        f"({correct / total:.2%})"
    )


if __name__ == "__main__":
    main()
