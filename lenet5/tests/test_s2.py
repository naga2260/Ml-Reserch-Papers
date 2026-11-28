
import numpy as np

from data_loader import load_mnist
from preprocessing import preprocess_images
from lenet_layers import c1_forward, s2_forward


np.random.seed(42)

# Load one MNIST image
x_train, y_train, x_test, y_test = load_mnist()

image = preprocess_images(x_train[:1])[0, 0]

# C1: six random 5x5 filters
filters = np.random.uniform(
    -0.05,
    0.05,
    size=(6, 5, 5),
).astype(np.float32)

c1_biases = np.zeros(6, dtype=np.float32)

c1_output = c1_forward(image, filters, c1_biases)

print("C1 output:", c1_output.shape)

# S2: initialize six trainable coefficients and biases
# 0.25 initially makes the weighted sum resemble a 2x2 average
coefficients = np.full(6, 0.25, dtype=np.float32)
s2_biases = np.zeros(6, dtype=np.float32)

s2_output = s2_forward(
    c1_output,
    coefficients,
    s2_biases,
)

print("S2 output:", s2_output.shape)
print("S2 minimum:", s2_output.min())
print("S2 maximum:", s2_output.max())

assert s2_output.shape == (6, 14, 14)
assert s2_output.min() >= -1.7159
assert s2_output.max() <= 1.7159

print("S2 forward pass successful!")

