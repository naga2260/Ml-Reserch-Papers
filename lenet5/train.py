
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from prototypes import build_digit_prototypes
from network import lenet_forward
from losses import rbf_bootstrap_loss
from training import train_epoch
from checkpoint import save_checkpoint


# Experiment configuration
SEED = 42
TRAIN_SIZE = 64
VALIDATION_SIZE = 32
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 1e-6

CHECKPOINT_PATH = "results/checkpoints/best_lenet5.npz"


def evaluate(params, prototypes, images, labels):
    """
    Evaluate average bootstrap loss and nearest-prototype accuracy.
    """

    total_loss = 0.0
    correct = 0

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

        prediction = int(np.argmin(distances))

        total_loss += loss

        if prediction == int(label):
            correct += 1

    average_loss = total_loss / len(images)
    accuracy = correct / len(images)

    return average_loss, accuracy


def main():

    print("=" * 55)
    print("LeNet-5 | MNIST Bootstrap Training")
    print("=" * 55)

    # 1. Load MNIST
    x_train, y_train, _, _ = load_mnist()

    # 2. Create reproducible train/validation split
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
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    # 3. Initialize network and fixed prototypes
    params = initialize_lenet(seed=SEED)
    prototypes = build_digit_prototypes()

    # 4. Initial evaluation
    initial_train_loss, initial_train_accuracy = evaluate(
        params,
        prototypes,
        train_images,
        train_labels,
    )

    initial_val_loss, initial_val_accuracy = evaluate(
        params,
        prototypes,
        validation_images,
        validation_labels,
    )

    print("\nInitial performance")
    print(
        f"Train loss: {initial_train_loss:.6f} | "
        f"Train accuracy: {initial_train_accuracy:.2%}"
    )
    print(
        f"Validation loss: {initial_val_loss:.6f} | "
        f"Validation accuracy: {initial_val_accuracy:.2%}"
    )

    # 5. Training loop
    best_val_loss = float("inf")
    best_epoch = 0

    print("\nStarting training...\n")

    for epoch in range(EPOCHS):

        epoch_loss = train_epoch(
            params=params,
            prototypes=prototypes,
            images=train_images,
            labels=train_labels,
            learning_rate=LEARNING_RATE,
            batch_size=BATCH_SIZE,
            seed=SEED + epoch,
        )

        train_loss, train_accuracy = evaluate(
            params,
            prototypes,
            train_images,
            train_labels,
        )

        val_loss, val_accuracy = evaluate(
            params,
            prototypes,
            validation_images,
            validation_labels,
        )

        if not np.isfinite(epoch_loss):
            raise FloatingPointError("Training loss became non-finite.")

        if not np.isfinite(val_loss):
            raise FloatingPointError("Validation loss became non-finite.")

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Batch loss: {epoch_loss:.6f} | "
            f"Train loss: {train_loss:.6f} | "
            f"Train accuracy: {train_accuracy:.2%} | "
            f"Val loss: {val_loss:.6f} | "
            f"Val accuracy: {val_accuracy:.2%}"
        )

        # 6. Save best checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1

            save_checkpoint(
                path=CHECKPOINT_PATH,
                params=params,
                prototypes=prototypes,
                epoch=best_epoch,
                validation_loss=best_val_loss,
            )

            print("  -> Best checkpoint saved!")

    print("\n" + "=" * 55)
    print("Training completed!")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print("=" * 55)


if __name__ == "__main__":
    main()
