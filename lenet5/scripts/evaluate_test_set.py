
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from network import lenet_forward
from checkpoint import load_checkpoint


SEED = 42

CHECKPOINT_PATH = (
    "results/checkpoints/map_large_j_160_lr_1e-04.npz"
)


def main():

    print("=" * 70)
    print("LeNet-5 | Official MNIST Test Evaluation")
    print("=" * 70)

    # Load official test data
    _, _, x_test, y_test = load_mnist()

    images = preprocess_images(x_test)[:, 0]
    labels = y_test

    # Load trained model
    params, prototypes, epoch, val_loss = load_checkpoint(
        CHECKPOINT_PATH,
        initialize_lenet(seed=SEED),
    )

    print(f"\nCheckpoint epoch: {epoch}")
    print(f"Validation MAP loss: {val_loss:.6f}")
    print(f"Test samples: {len(images)}")

    confusion = np.zeros((10, 10), dtype=np.int64)

    correct = 0

    for index, (image, label) in enumerate(zip(images, labels)):

        distances, _ = lenet_forward(
            image,
            params,
            prototypes,
        )

        prediction = int(np.argmin(distances))
        label = int(label)

        confusion[label, prediction] += 1

        if prediction == label:
            correct += 1

        if (index + 1) % 1000 == 0:
            print(f"Evaluated {index + 1}/{len(images)} images")

    accuracy = correct / len(images)

    print("\n" + "=" * 70)
    print("TEST RESULTS")
    print("=" * 70)

    print(f"Correct predictions: {correct}/{len(images)}")
    print(f"Test accuracy: {accuracy:.2%}")

    print("\nPer-digit accuracy:")

    for digit in range(10):

        total = np.sum(confusion[digit])
        digit_correct = confusion[digit, digit]

        print(
            f"Digit {digit}: "
            f"{digit_correct}/{total} "
            f"({digit_correct / total:.2%})"
        )

    print("\nConfusion matrix:")
    print(confusion)


if __name__ == "__main__":
    main()
