
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from prototypes import build_digit_prototypes
from network import lenet_forward
from checkpoint import load_checkpoint


SEED = 42
TRAIN_SIZE = 512
VALIDATION_SIZE = 256

J = 160.0

CHECKPOINT_PATH = (
    "results/checkpoints/map_large_j_160_lr_1e-04.npz"
)


def evaluate_model(name, params, prototypes, images, labels):

    confusion = np.zeros((10, 10), dtype=int)

    margins = []
    correct_distances = []
    predictions = []

    for image, label in zip(images, labels):

        distances, _ = lenet_forward(
            image,
            params,
            prototypes,
        )

        label = int(label)
        prediction = int(np.argmin(distances))

        wrong_distances = distances.copy()
        wrong_distances[label] = np.inf

        nearest_wrong = float(np.min(wrong_distances))
        correct_distance = float(distances[label])

        margin = nearest_wrong - correct_distance

        margins.append(margin)
        correct_distances.append(correct_distance)
        predictions.append(prediction)

        confusion[label, prediction] += 1

    margins = np.asarray(margins)
    predictions = np.asarray(predictions)

    accuracy = np.mean(predictions == labels)

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    print(f"Accuracy: {accuracy:.2%}")
    print(
        f"Average correct distance: "
        f"{np.mean(correct_distances):.4f}"
    )
    print(f"Average margin: {np.mean(margins):.4f}")
    print(
        f"Positive margins: "
        f"{np.sum(margins > 0)} / {len(margins)}"
    )

    print("\nPredicted class distribution:")
    print(np.bincount(predictions, minlength=10))

    print("\nConfusion matrix:")
    print(confusion)

    print("\nPer-digit accuracy:")

    for digit in range(10):

        total = np.sum(labels == digit)
        correct = confusion[digit, digit]

        if total > 0:
            print(
                f"Digit {digit}: "
                f"{correct}/{total} "
                f"({correct / total:.2%})"
            )

    return {
        "accuracy": accuracy,
        "average_margin": np.mean(margins),
        "average_correct_distance": np.mean(correct_distances),
    }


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

    # Initial model
    initial_params = initialize_lenet(seed=SEED)
    initial_prototypes = build_digit_prototypes()

    # Trained model
    trained_params, trained_prototypes, epoch, val_loss = (
        load_checkpoint(
            CHECKPOINT_PATH,
            initialize_lenet(seed=SEED),
        )
    )

    print("\nMODEL COMPARISON")
    print("=" * 75)
    print(f"MAP j: {J}")
    print(f"Trained checkpoint epoch: {epoch}")
    print(f"Checkpoint validation loss: {val_loss:.6f}")
    print(f"Validation samples: {len(images)}")

    initial_results = evaluate_model(
        "INITIAL MODEL",
        initial_params,
        initial_prototypes,
        images,
        labels,
    )

    trained_results = evaluate_model(
        "TRAINED MODEL | 512 training images",
        trained_params,
        trained_prototypes,
        images,
        labels,
    )

    print("\n" + "=" * 75)
    print("SUMMARY")
    print("=" * 75)

    print(
        f"Initial accuracy: "
        f"{initial_results['accuracy']:.2%}"
    )

    print(
        f"Trained accuracy: "
        f"{trained_results['accuracy']:.2%}"
    )

    print(
        f"Accuracy improvement: "
        f"{trained_results['accuracy'] - initial_results['accuracy']:.2%}"
    )

    print(
        f"Initial average margin: "
        f"{initial_results['average_margin']:.4f}"
    )

    print(
        f"Trained average margin: "
        f"{trained_results['average_margin']:.4f}"
    )


if __name__ == "__main__":
    main()
