
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from lenet_layers import c1_forward


# Reproducible random initialization
np.random.seed(42)

# Load MNIST
x_train, y_train, x_test, y_test = load_mnist()

# Prepare one image
image = preprocess_images(x_train[:1])[0, 0]

# Initialize six random 5x5 filters
filters = np.random.uniform(
    -0.05,
    0.05,
    size=(6, 5, 5),
).astype(np.float32)

# Initialize six biases
biases = np.zeros(6, dtype=np.float32)

# C1 forward pass
feature_maps = c1_forward(image, filters, biases)

print("Input shape:", image.shape)
print("Filter shape:", filters.shape)
print("Feature maps shape:", feature_maps.shape)

print("Activation minimum:", feature_maps.min())
print("Activation maximum:", feature_maps.max())

# Validate
assert feature_maps.shape == (6, 28, 28)
assert feature_maps.min() >= -1.7159
assert feature_maps.max() <= 1.7159

print("C1 forward pass successful!")

import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 3, figsize=(10, 7))

for i, ax in enumerate(axes.flat):
    ax.imshow(feature_maps[i], cmap="gray")
    ax.set_title(f"C1 Filter {i + 1}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("results/c1_feature_maps.png")
plt.show()