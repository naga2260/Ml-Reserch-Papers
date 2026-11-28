
import numpy as np
import matplotlib.pyplot as plt

from convolution import conv2d
from preprocessing import preprocess_images
from data_loader import load_mnist


# Load MNIST
x_train, y_train, x_test, y_test = load_mnist()

# Prepare the first image
image = preprocess_images(x_train[:1])[0, 0]

# A vertical-edge filter
vertical_filter = np.array(
    [
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1],
    ],
    dtype=np.float32,
)

# A horizontal-edge filter
horizontal_filter = np.array(
    [
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1],
    ],
    dtype=np.float32,
)

# Add a filter dimension
filters = np.stack(
    [vertical_filter, horizontal_filter]
)

biases = np.zeros(2, dtype=np.float32)

# Apply convolution
feature_maps = conv2d(image, filters, biases)

print("Input image shape:", image.shape)
print("Feature maps shape:", feature_maps.shape)

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image, cmap="gray")
axes[0].set_title(f"Original digit: {y_train[0]}")

axes[1].imshow(feature_maps[0], cmap="gray")
axes[1].set_title("Vertical edges")

axes[2].imshow(feature_maps[1], cmap="gray")
axes[2].set_title("Horizontal edges")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("results/feature_maps.png")
plt.show()
