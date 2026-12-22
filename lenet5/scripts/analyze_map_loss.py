
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from initialization import initialize_lenet
from checkpoint import load_checkpoint
from network import lenet_forward
from losses import rbf_map_loss


SEED = 42
CHECKPOINT_PATH = "results/checkpoints/best_lenet5.npz"

# Recreate the exact validation split used during training.
x_train, y_train, _, _ = load_mnist()

indices = np.random.default_rng(SEED).permutation(len(x_train))
validation_indices = indices[64:96]

x_validation = preprocess_images(
    x_train[validation_indices]
)[:, 0]

y_validation = y_train[validation_indices]

# Load the trained model.
params = initialize_lenet(seed=SEED)

params, prototypes, epoch, validation_loss = load_checkpoint(
    CHECKPOINT_PATH,
    params
)

# Use the first validation image for every experiment.
image = x_validation[0]
label = int(y_validation[0])

distances, _ = lenet_forward(image, params, prototypes)

print(f"Checkpoint epoch: {epoch}")
print(f"Validation image index: 0")
print(f"Actual digit: {label}")
print("\nDistances to all prototypes:")
print(np.round(distances, 4))

print("\nMAP LOSS EXPERIMENT")
print("=" * 65)

j_values = [5, 100, 120, 140, 160]

for j in j_values:
    loss, gradients = rbf_map_loss(
        distances,
        label,
        j=j
    )

    correct_gradient = gradients[label]

    incorrect_gradients = np.delete(gradients, label)

    print(f"\nj = {j}")
    print(f"Loss: {loss:.8f}")
    print(f"Correct-class gradient: {correct_gradient:.8e}")
    print(
        "Largest incorrect-class gradient:",
        f"{np.max(np.abs(incorrect_gradients)):.8e}"
    )
    print(f"Gradient vector: {np.round(gradients, 8)}")
