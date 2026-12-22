import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from prototypes import build_digit_prototypes
from network import lenet_forward
from losses import rbf_map_loss
from training import train_epoch
from checkpoint import save_checkpoint
import time


# Experiment configuration
SEED = 42
TRAIN_SIZE = 1024
VALIDATION_SIZE = 512

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATES = [1e-4]

J_VALUE = 160.0


def evaluate(params, prototypes, images, labels, j):
    """
    Evaluate MAP loss and nearest-prototype accuracy.
    """

    total_loss = 0.0
    correct = 0

    for image, label in zip(images, labels):

        distances, _ = lenet_forward(
            image,
            params,
            prototypes,
        )

        loss, _ = rbf_map_loss(
            distances,
            int(label),
            j=j,
        )

        prediction = int(np.argmin(distances))

        total_loss += loss

        if prediction == int(label):
            correct += 1

    average_loss = total_loss / len(images)
    accuracy = correct / len(images)

    return average_loss, accuracy


def run_experiment(
    learning_rate,
    j,
    train_images,
    train_labels,
    validation_images,
    validation_labels,
):
    """
    Train one fresh model using a particular rubbish-class penalty.
    """

    print(
        f"MAP EXPERIMENT | j = {j} | "
        f"learning rate = {learning_rate}"
    )

    # Identical initialization for every experiment
    params = initialize_lenet(seed=SEED)
    prototypes = build_digit_prototypes()

    initial_train_loss, initial_train_accuracy = evaluate(
        params, prototypes, train_images, train_labels, j
    )

    initial_val_loss, initial_val_accuracy = evaluate(
        params, prototypes, validation_images, validation_labels, j
    )

    print("\nInitial performance")
    print(
        f"Train MAP loss: {initial_train_loss:.6f} | "
        f"Train accuracy: {initial_train_accuracy:.2%}"
    )
    print(
        f"Val MAP loss: {initial_val_loss:.6f} | "
        f"Val accuracy: {initial_val_accuracy:.2%}"
    )

    best_val_loss = float("inf")
    best_epoch = 0

    checkpoint_path = (
        f"results/checkpoints/map_1024_j_{int(j)}_lr_{learning_rate:.0e}.npz"
    )

    experiment_start = time.perf_counter()

    for epoch in range(EPOCHS):

        epoch_loss = train_epoch(
            params=params,
            prototypes=prototypes,
            images=train_images,
            labels=train_labels,
            learning_rate=learning_rate,
            batch_size=BATCH_SIZE,
            seed=SEED + epoch,
            loss_function=rbf_map_loss,
            loss_kwargs={"j": j},
        )

        train_loss, train_accuracy = evaluate(
            params, prototypes, train_images, train_labels, j
        )

        val_loss, val_accuracy = evaluate(
            params, prototypes, validation_images, validation_labels, j
        )

        if not np.isfinite(epoch_loss):
            raise FloatingPointError(
                f"Training loss became non-finite for j={j}."
            )

        if not np.isfinite(val_loss):
            raise FloatingPointError(
                f"Validation loss became non-finite for j={j}."
            )

        experiment_duration = time.perf_counter() - experiment_start

        print(
            f"\nTraining duration: "
            f"{experiment_duration:.2f} seconds"
        )
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Batch MAP loss: {epoch_loss:.6f} | "
            f"Train MAP loss: {train_loss:.6f} | "
            f"Train accuracy: {train_accuracy:.2%} | "
            f"Val MAP loss: {val_loss:.6f} | "
            f"Val accuracy: {val_accuracy:.2%}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1

            save_checkpoint(
                path=checkpoint_path,
                params=params,
                prototypes=prototypes,
                epoch=best_epoch,
                validation_loss=best_val_loss,
            )

            print("  -> Best checkpoint saved!")

    print(f"\nBest epoch for j={j}: {best_epoch}")
    print(f"Best validation MAP loss: {best_val_loss:.6f}")
    print(f"Checkpoint: {checkpoint_path}")

    return {
        "learning_rate": learning_rate,
        "j": j,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
    }


def main():

    print("=" * 65)
    print("LeNet-5 | MAP Loss Experiments")
    print("=" * 65)

    # 1. Load MNIST
    x_train, y_train, _, _ = load_mnist()

    # 2. Recreate the exact same train/validation split
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(x_train))

    train_indices = indices[:TRAIN_SIZE]

    validation_indices = indices[
        TRAIN_SIZE:TRAIN_SIZE + VALIDATION_SIZE
    ]

    train_images = preprocess_images(
        x_train[train_indices]
    )[:, 0]

    train_labels = y_train[train_indices]

    validation_images = preprocess_images(
        x_train[validation_indices]
    )[:, 0]

    validation_labels = y_train[validation_indices]

    print(f"\nTraining images: {len(train_images)}")
    print(f"Validation images: {len(validation_images)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs per experiment: {EPOCHS}")
    print(f"Fixed j: {J_VALUE}")
    print(f"Learning rates: {LEARNING_RATES}")

    # 3. Run independent experiments
    results = []

    for learning_rate in LEARNING_RATES:
        result = run_experiment(
            learning_rate,
            J_VALUE,
            train_images,
            train_labels,
            validation_images,
            validation_labels,
        )
        results.append(result)

    # 4. Compare results
    print("\n" + "=" * 75)
    print("FINAL LEARNING RATE COMPARISON")
    print("=" * 75)
    print(
        f"{'Learning rate':>15} | "
        f"{'Best epoch':>10} | "
        f"{'Validation MAP loss':>20}"
    )
    for result in results:
        print(
            f"{result['learning_rate']:>15.0e} | "
            f"{result['best_epoch']:>10} | "
            f"{result['best_validation_loss']:>20.6f}"
        )


if __name__ == "__main__":
    main()