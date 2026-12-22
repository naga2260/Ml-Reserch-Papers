
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from prototypes import build_digit_prototypes
from network import lenet_forward
from checkpoint import load_checkpoint


SEED = 42
TRAIN_SIZE = 64
VALIDATION_SIZE = 32


def calculate_distance_matrix(params, prototypes, images, labels):

    distance_sums = np.zeros((10, 10), dtype=np.float64)
    class_counts = np.zeros(10, dtype=np.int64)
    correct_predictions = np.zeros(10, dtype=np.int64)

    for image, label in zip(images, labels):

        label = int(label)

        distances, _ = lenet_forward(
            image,
            params,
            prototypes,
        )

        distance_sums[label] += distances
        class_counts[label] += 1

        prediction = int(np.argmin(distances))

        if prediction == label:
            correct_predictions[label] += 1

    averages = np.full((10, 10), np.nan)

    for digit in range(10):
        if class_counts[digit] > 0:
            averages[digit] = (
                distance_sums[digit] / class_counts[digit]
            )

    return averages, class_counts, correct_predictions


def print_results(title, matrix, counts, correct):

    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

    print("\nAverage distance matrix")
    print("Rows = actual digit | Columns = prototype digit\n")

    print("Actual | " + " ".join(f"{i:8d}" for i in range(10)))
    print("-" * 85)

    for digit in range(10):

        if counts[digit] == 0:
            print(f"{digit:6d} | No samples")
            continue

        values = " ".join(
            f"{value:8.2f}" for value in matrix[digit]
        )

        print(f"{digit:6d} | {values}")

    print("\nPer-class accuracy")

    for digit in range(10):

        if counts[digit] == 0:
            continue

        accuracy = correct[digit] / counts[digit]

        print(
            f"Digit {digit}: {correct[digit]}/{counts[digit]} "
            f"({accuracy:.1%})"
        )


def main():

    x_train, y_train, _, _ = load_mnist()

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(x_train))

    validation_indices = indices[
        TRAIN_SIZE:TRAIN_SIZE + VALIDATION_SIZE
    ]

    images = preprocess_images(
        x_train[validation_indices]
    )[:, 0]

    labels = y_train[validation_indices]

    prototypes = build_digit_prototypes()

    # Initial model
    initial_params = initialize_lenet(seed=SEED)

    initial_matrix, counts, correct = calculate_distance_matrix(
        initial_params,
        prototypes,
        images,
        labels,
    )

    print_results(
        "INITIAL MODEL",
        initial_matrix,
        counts,
        correct,
    )

    # Trained MAP model
    trained_params, trained_prototypes, epoch, val_loss = (
        load_checkpoint(
            "results/checkpoints/map_j_160.npz",
            initialize_lenet(seed=SEED),
        )
    )

    trained_matrix, counts, correct = calculate_distance_matrix(
        trained_params,
        trained_prototypes,
        images,
        labels,
    )

    print(f"\nLoaded MAP checkpoint from epoch {epoch}")
    print(f"Validation MAP loss: {val_loss:.6f}")

    print_results(
        "TRAINED MODEL (j=160)",
        trained_matrix,
        counts,
        correct,
    )


if __name__ == "__main__":
    main()
