
import numpy as np

from lenet_layers import c1_forward, c1_backward

np.random.seed(42)

image = np.random.randn(32, 32).astype(np.float32)

filters = (
    np.random.randn(6, 5, 5) * 0.1
).astype(np.float32)

biases = np.zeros(6, dtype=np.float32)

d_output = np.random.randn(6, 28, 28).astype(np.float32)

# Forward pass
output = c1_forward(image, filters, biases)

# Backward pass
d_image, d_filters, d_biases = c1_backward(
    image,
    filters,
    biases,
    d_output,
)

print("C1 output:", output.shape)
print("Image gradient:", d_image.shape)
print("Filter gradients:", d_filters.shape)
print("Bias gradients:", d_biases.shape)

assert output.shape == (6, 28, 28)
assert d_image.shape == (32, 32)
assert d_filters.shape == (6, 5, 5)
assert d_biases.shape == (6,)

assert np.all(np.isfinite(d_image))
assert np.all(np.isfinite(d_filters))
assert np.all(np.isfinite(d_biases))

print("\nC1 backward tests passed!")
