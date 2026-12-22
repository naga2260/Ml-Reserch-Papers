
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from checkpoint import load_checkpoint
from network import lenet_forward


def main():
    x_train, y_train, _, _ = load_mnist()

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(x_train))

    train_indices = indices[:64]
    validation_indices = indices[64:96]

    train_labels = y_train[train_indices]
    validation_labels = y_train[validation_indices]

    images = preprocess_images(
        x_train[validation_indices]
    )[:, 0]

    template = initialize_lenet(seed=999)

    params, prototypes, epoch, val_loss = load_checkpoint(
        "results/checkpoints/best_lenet5.npz",
        template,
    )

    print("\nTRAINING CLASS DISTRIBUTION")
    print(np.bincount(train_labels, minlength=10))

    print("\nVALIDATION CLASS DISTRIBUTION")
    print(np.bincount(validation_labels, minlength=10))

    print("\nPROTOTYPE DISTANCE ANALYSIS")
    print(
        "Image | Actual | Predicted | Correct distance | "
        "Nearest wrong distance | Margin"
    )

    margins = []
    correct_distances = []

    for index, (image, label) in enumerate(
        zip(images, validation_labels)
    ):
        distances, _ = lenet_forward(
            image,
            params,
            prototypes,
        )

        label = int(label)
        prediction = int(np.argmin(distances))

        wrong_distances = distances.copy()
        wrong_distances[label] = np.inf

        nearest_wrong_distance = float(
            np.min(wrong_distances)
        )

        correct_distance = float(distances[label])

        margin = nearest_wrong_distance - correct_distance

        margins.append(margin)
        correct_distances.append(correct_distance)

        print(
            f"{index:5d} | {label:6d} | {prediction:9d} | "
            f"{correct_distance:16.4f} | "
            f"{nearest_wrong_distance:21.4f} | "
            f"{margin:7.4f}"
        )

    print("\nSUMMARY")
    print(
        "Average correct-class distance:",
        np.mean(correct_distances),
    )
    print(
        "Average classification margin:",
        np.mean(margins),
    )
    print(
        "Positive margins:",
        np.sum(np.array(margins) > 0),
        "/",
        len(margins),
    )


if __name__ == "__main__":
    main()
